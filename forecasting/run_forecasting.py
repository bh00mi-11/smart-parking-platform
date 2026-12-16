"""CLI entrypoint for training and evaluating the occupancy forecasting baseline."""

from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path

import pandas as pd

from .baselines import HistoricalAverageBaseline, SameTimeLastWeekBaseline
from .config import DEFAULT_TRUTH_CSV, HORIZONS_MINUTES, STEP_MINUTES, TRAIN_DAYS
from .data import load_truth_dataset, split_train_test_chronological
from .evaluate import evaluate_by_zone_table, evaluate_predictions_table
from .features import build_feature_table, prepare_horizon_splits, target_column_name
from .model import LightGBMHorizonModel, load_lightgbm


def run_pipeline(
    data_path: str | Path = DEFAULT_TRUTH_CSV,
    train_days: int = TRAIN_DAYS,
    by_zone: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Run chronological forecasting evaluation for LightGBM and both baselines."""
    # Fail fast if LightGBM is unavailable rather than silently substituting a model.
    load_lightgbm()

    raw_df = load_truth_dataset(data_path)
    train_raw, test_raw, split_ts = split_train_test_chronological(raw_df, train_days=train_days)

    print(
        f"Loaded {len(raw_df):,} rows across {raw_df['zone_id'].nunique()} zones "
        f"({raw_df['timestamp'].min()} -> {raw_df['timestamp'].max()})."
    )
    print(
        f"Chronological split at {split_ts}: "
        f"train raw={len(train_raw):,} rows, test raw={len(test_raw):,} rows."
    )

    feat_df, feature_columns = build_feature_table(raw_df, step_minutes=STEP_MINUTES)

    # Fit baselines strictly on observed historical data.
    hist_avg_baseline = HistoricalAverageBaseline().fit(train_raw)
    last_week_baseline = SameTimeLastWeekBaseline(raw_df)

    overall_tables = []
    zone_tables = []

    for horizon_min in HORIZONS_MINUTES:
        target_col = target_column_name(horizon_min)
        train_split, test_split = prepare_horizon_splits(
            feat_df,
            split_ts=split_ts,
            horizon_minutes=horizon_min,
        )

        # Sanity assertions verifying zero leakage across the chronological boundary.
        max_train_target_ts = (
            train_split["timestamp"] + timedelta(minutes=horizon_min)
        ).max()
        if max_train_target_ts >= split_ts:
            raise AssertionError(
                f"Data leakage detected: training target timestamp {max_train_target_ts} >= {split_ts}."
            )
        if test_split["timestamp"].min() < split_ts:
            raise AssertionError("Data leakage detected: test origin precedes split_ts.")

        lgbm_model = LightGBMHorizonModel(
            horizon_minutes=horizon_min,
            feature_columns=feature_columns,
        ).fit(train_split)

        predictions = {
            "Historical Average": hist_avg_baseline.predict(test_split, horizon_min),
            "Same-Time Last Week": last_week_baseline.predict(test_split, horizon_min),
            "LightGBM": lgbm_model.predict(test_split),
        }

        overall_tables.append(
            evaluate_predictions_table(
                test_split,
                target_col=target_col,
                predictions_by_model=predictions,
                horizon_minutes=horizon_min,
            )
        )
        if by_zone:
            zone_tables.append(
                evaluate_by_zone_table(
                    test_split,
                    target_col=target_col,
                    predictions_by_model=predictions,
                    horizon_minutes=horizon_min,
                )
            )

    overall_df = pd.concat(overall_tables, ignore_index=True)
    zone_df = pd.concat(zone_tables, ignore_index=True) if by_zone and zone_tables else None
    return overall_df, zone_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate occupancy forecasting baselines vs LightGBM."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_TRUTH_CSV,
        help="Path to simulator truth.csv (default: backend/sim_out/truth.csv).",
    )
    parser.add_argument(
        "--train-days",
        type=int,
        default=TRAIN_DAYS,
        help="Number of initial days used for chronological training split (default: 7).",
    )
    parser.add_argument(
        "--by-zone",
        action="store_true",
        help="Also print per-zone MAE and RMSE breakdown.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overall_df, zone_df = run_pipeline(
        data_path=args.data_path,
        train_days=args.train_days,
        by_zone=args.by_zone,
    )

    print("\n=== Occupancy Forecasting Comparison (MAE / RMSE in occupied slots) ===")
    formatted = overall_df.copy()
    formatted["mae"] = formatted["mae"].map(lambda v: f"{v:.3f}")
    formatted["rmse"] = formatted["rmse"].map(lambda v: f"{v:.3f}")
    print(formatted.to_string(index=False))

    if zone_df is not None:
        print("\n=== Per-Zone Breakdown ===")
        formatted_zone = zone_df.copy()
        formatted_zone["mae"] = formatted_zone["mae"].map(lambda v: f"{v:.3f}")
        formatted_zone["rmse"] = formatted_zone["rmse"].map(lambda v: f"{v:.3f}")
        print(formatted_zone.to_string(index=False))


if __name__ == "__main__":
    main()

