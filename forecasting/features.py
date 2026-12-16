"""Leakage-free feature engineering and multi-horizon target construction."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from .config import (
    ALL_LAG_MINUTES,
    DIFF_MINUTES,
    HORIZONS_MINUTES,
    REQUIRED_LAG_MINUTES,
    ROLLING_WINDOWS_MINUTES,
    STEP_MINUTES,
)


def target_column_name(horizon_minutes: int) -> str:
    """Return the standardized target column name for a forecast horizon."""
    return f"target_occupied_{horizon_minutes}m"


def _add_zone_time_series_features(group: pd.DataFrame, step_minutes: int) -> pd.DataFrame:
    """Compute past-only lag, rolling, diff, and future target columns for one zone."""
    g = group.sort_values("timestamp", kind="mergesort").copy()

    # Recent occupancy lags (strictly at t - k <= t), verified for exact timestamp spacing.
    for lag_min in ALL_LAG_MINUTES:
        steps = lag_min // step_minutes
        if lag_min % step_minutes != 0 or steps <= 0:
            raise ValueError(f"Lag {lag_min}m is not a positive multiple of {step_minutes}m.")
        shifted_occ = g["occupied"].shift(steps)
        shifted_ts = g["timestamp"].shift(steps)
        valid_gap = (g["timestamp"] - shifted_ts) == timedelta(minutes=lag_min)
        g[f"occ_lag_{lag_min}m"] = shifted_occ.where(valid_gap)

    # Short-term occupancy change up to forecast origin t.
    for diff_min in DIFF_MINUTES:
        lag_col = f"occ_lag_{diff_min}m"
        g[f"occ_diff_{diff_min}m"] = g["occupied"] - g[lag_col]

    # Past-only time-aware rolling statistics ending at forecast origin t,
    # masked when any expected step inside the window is missing.
    ts_indexed_occ = g.set_index("timestamp")["occupied"]
    for win_min in ROLLING_WINDOWS_MINUTES:
        steps = win_min // step_minutes
        if win_min % step_minutes != 0 or steps <= 0:
            raise ValueError(f"Rolling window {win_min}m is not a positive multiple of {step_minutes}m.")
        expected_span = timedelta(minutes=(steps - 1) * step_minutes)
        valid_window = (g["timestamp"] - g["timestamp"].shift(steps - 1)) == expected_span

        roll = ts_indexed_occ.rolling(f"{win_min}min", min_periods=steps)
        roll_mean = pd.Series(roll.mean().to_numpy(dtype=float), index=g.index)
        roll_std = pd.Series(roll.std(ddof=0).to_numpy(dtype=float), index=g.index)

        g[f"occ_roll_mean_{win_min}m"] = roll_mean.where(valid_window)
        g[f"occ_roll_std_{win_min}m"] = roll_std.where(valid_window)

    # Multi-horizon future targets (occupied at t + horizon_minutes).
    for horizon_min in HORIZONS_MINUTES:
        steps = horizon_min // step_minutes
        if horizon_min % step_minutes != 0 or steps <= 0:
            raise ValueError(f"Horizon {horizon_min}m is not a positive multiple of {step_minutes}m.")
        future_occ = g["occupied"].shift(-steps)
        future_ts = g["timestamp"].shift(-steps)
        valid_future = (future_ts - g["timestamp"]) == timedelta(minutes=horizon_min)
        g[target_column_name(horizon_min)] = future_occ.where(valid_future)

    return g


def build_feature_table(
    df: pd.DataFrame,
    step_minutes: int = STEP_MINUTES,
) -> tuple[pd.DataFrame, list[str]]:
    """Build leakage-free features at forecast origin t and multi-horizon targets.

    Important leakage guarantees:
    - Features only depend on observations at or before forecast origin ``t``.
    - Grouping by ``zone_id`` prevents cross-zone contamination.
    - Test rows naturally inherit earlier observed lags from the training period
      without peeking into future values.
    - Categorical encoding of ``zone_id`` and ``zone_type`` is NOT applied here;
      it is fitted strictly on the training split via :func:`encode_categorical_features`.
    """
    sorted_df = df.sort_values(["zone_id", "timestamp"], kind="mergesort").copy()

    enriched_groups = [
        _add_zone_time_series_features(group, step_minutes=step_minutes)
        for _, group in sorted_df.groupby("zone_id", sort=False)
    ]
    feat_df = pd.concat(enriched_groups, ignore_index=True)
    feat_df = feat_df.sort_values(["zone_id", "timestamp"], kind="mergesort").reset_index(drop=True)

    # Calendar / time-of-day features known at forecast origin t.
    feat_df["is_weekend"] = (feat_df["weekday"] >= 5).astype(int)
    feat_df["hour_sin"] = np.sin(2.0 * np.pi * feat_df["hour_local"] / 24.0)
    feat_df["hour_cos"] = np.cos(2.0 * np.pi * feat_df["hour_local"] / 24.0)
    feat_df["weekday_sin"] = np.sin(2.0 * np.pi * feat_df["weekday"] / 7.0)
    feat_df["weekday_cos"] = np.cos(2.0 * np.pi * feat_df["weekday"] / 7.0)
    feat_df["occupancy_rate"] = feat_df["occupied"] / feat_df["capacity"]

    feature_columns = [
        "zone_id_code",
        "zone_type_code",
        "capacity",
        "hour_local",
        "weekday",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "weekday_sin",
        "weekday_cos",
        "event_flag",
        "occupied",
        "occupancy_rate",
    ]
    feature_columns.extend(f"occ_lag_{m}m" for m in ALL_LAG_MINUTES)
    feature_columns.extend(f"occ_diff_{m}m" for m in DIFF_MINUTES)
    for win_min in ROLLING_WINDOWS_MINUTES:
        feature_columns.append(f"occ_roll_mean_{win_min}m")
        feature_columns.append(f"occ_roll_std_{win_min}m")

    return feat_df, feature_columns


def encode_categorical_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit zone_id and zone_type integer mappings strictly on train_df."""
    train_out = train_df.copy()
    test_out = test_df.copy()

    zone_categories = sorted(train_out["zone_id"].unique().tolist())
    zone_map = {zone: idx for idx, zone in enumerate(zone_categories)}

    type_categories = sorted(train_out["zone_type"].unique().tolist())
    type_map = {ztype: idx for idx, ztype in enumerate(type_categories)}

    train_out["zone_id_code"] = train_out["zone_id"].map(zone_map).fillna(-1).astype(int)
    test_out["zone_id_code"] = test_out["zone_id"].map(zone_map).fillna(-1).astype(int)

    train_out["zone_type_code"] = train_out["zone_type"].map(type_map).fillna(-1).astype(int)
    test_out["zone_type_code"] = test_out["zone_type"].map(type_map).fillna(-1).astype(int)

    return train_out, test_out


def prepare_horizon_splits(
    feat_df: pd.DataFrame,
    split_ts: pd.Timestamp,
    horizon_minutes: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract leakage-free train and test DataFrames for a specific horizon.

    Guarantees:
    - Training rows satisfy BOTH ``timestamp < split_ts`` AND
      ``timestamp + horizon_minutes < split_ts`` so training targets remain
      strictly inside the training period.
    - Test rows satisfy ``timestamp >= split_ts`` and have a valid target.
    - Rows missing required short-term warmup lags are dropped within each split.
    """
    target_col = target_column_name(horizon_minutes)
    required_cols = [f"occ_lag_{m}m" for m in REQUIRED_LAG_MINUTES] + [
        f"occ_roll_mean_{w}m" for w in ROLLING_WINDOWS_MINUTES
    ] + [target_col]

    target_ts = feat_df["timestamp"] + timedelta(minutes=horizon_minutes)

    train_mask = (feat_df["timestamp"] < split_ts) & (target_ts < split_ts)
    test_mask = feat_df["timestamp"] >= split_ts

    train_split = feat_df[train_mask].dropna(subset=required_cols).copy()
    test_split = feat_df[test_mask].dropna(subset=required_cols).copy()

    train_split, test_split = encode_categorical_features(train_split, test_split)
    return train_split, test_split

