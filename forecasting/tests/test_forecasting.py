"""Unit tests for the occupancy forecasting baseline module."""

from __future__ import annotations

import builtins
import math
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from forecasting.baselines import HistoricalAverageBaseline, SameTimeLastWeekBaseline
from forecasting.data import split_train_test_chronological
from forecasting.evaluate import compute_regression_metrics
from forecasting.features import (
    build_feature_table,
    prepare_horizon_splits,
    target_column_name,
)
from forecasting.model import LightGBMHorizonModel, load_lightgbm


def _make_synthetic_dataset(days: int = 14) -> pd.DataFrame:
    """Create deterministic 5-minute multi-zone data matching truth.csv schema."""
    timestamps = pd.date_range("2026-11-01T00:00:00Z", periods=days * 288, freq="5min", tz="UTC")
    rows = []
    for zone_id, capacity, offset in [("ZONE-A", 50, 5), ("ZONE-B", 100, 30)]:
        for i, ts in enumerate(timestamps):
            local = ts + timedelta(hours=5.5)
            occ = int(min(capacity, max(0, offset + (i % 20))))
            rows.append(
                {
                    "timestamp": ts,
                    "facility_id": "FAC-TEST",
                    "zone_id": zone_id,
                    "zone_type": "managed",
                    "capacity": capacity,
                    "occupied": occ,
                    "free": capacity - occ,
                    "event_flag": 1 if (local.weekday() == 5 and 18 <= local.hour <= 20) else 0,
                    "weekday": local.weekday(),
                    "hour_local": round(local.hour + local.minute / 60.0, 2),
                }
            )
    return pd.DataFrame(rows).sort_values(["zone_id", "timestamp"]).reset_index(drop=True)


def test_chronological_split_and_no_target_leakage():
    df = _make_synthetic_dataset(days=14)
    _, _, split_ts = split_train_test_chronological(df, train_days=7)
    feat_df, _ = build_feature_table(df, step_minutes=5)

    for horizon_min in (15, 30, 60):
        train_split, test_split = prepare_horizon_splits(
            feat_df,
            split_ts=split_ts,
            horizon_minutes=horizon_min,
        )
        assert (train_split["timestamp"] < split_ts).all()
        train_target_ts = train_split["timestamp"] + timedelta(minutes=horizon_min)
        assert (train_target_ts < split_ts).all(), "Training target crossed into test period"
        assert (test_split["timestamp"] >= split_ts).all()

        # First test timestamp at split_ts should retain valid short lags from training history.
        first_test_rows = test_split[test_split["timestamp"] == split_ts]
        assert len(first_test_rows) == 2
        assert first_test_rows["occ_lag_5m"].notna().all()
        assert first_test_rows["occ_lag_60m"].notna().all()


def test_no_cross_zone_lag_or_target_leakage():
    timestamps = pd.date_range("2026-11-01T00:00:00Z", periods=10, freq="5min", tz="UTC")
    rows = []
    for zone_id, base in [("ZONE-A", 10), ("ZONE-B", 80)]:
        for i, ts in enumerate(timestamps):
            local = ts + timedelta(hours=5.5)
            occ = base + i
            rows.append(
                {
                    "timestamp": ts,
                    "facility_id": "FAC-TEST",
                    "zone_id": zone_id,
                    "zone_type": "managed",
                    "capacity": 100,
                    "occupied": occ,
                    "free": 100 - occ,
                    "event_flag": 0,
                    "weekday": local.weekday(),
                    "hour_local": round(local.hour + local.minute / 60.0, 2),
                }
            )
    df = pd.DataFrame(rows)
    feat_df, _ = build_feature_table(df, step_minutes=5)

    zone_b = feat_df[feat_df["zone_id"] == "ZONE-B"].reset_index(drop=True)
    assert pd.isna(zone_b.loc[0, "occ_lag_5m"])
    assert zone_b.loc[1, "occ_lag_5m"] == 80
    assert zone_b.loc[0, target_column_name(15)] == 83
    assert pd.isna(zone_b.loc[9, target_column_name(15)])


def test_rolling_features_mask_missing_timestamps():
    # 10 consecutive 5-minute steps with 00:15Z missing (index 3 skipped).
    timestamps = [
        ts
        for i, ts in enumerate(
            pd.date_range("2026-11-01T00:00:00Z", periods=13, freq="5min", tz="UTC")
        )
        if i != 3
    ]
    rows = []
    for i, ts in enumerate(timestamps):
        local = ts + timedelta(hours=5.5)
        rows.append(
            {
                "timestamp": ts,
                "facility_id": "FAC-TEST",
                "zone_id": "ZONE-A",
                "zone_type": "managed",
                "capacity": 100,
                "occupied": 10 + i,
                "free": 90 - i,
                "event_flag": 0,
                "weekday": local.weekday(),
                "hour_local": round(local.hour + local.minute / 60.0, 2),
            }
        )
    df = pd.DataFrame(rows)
    feat_df, _ = build_feature_table(df, step_minutes=5)

    # First continuous 6-step (30-min) window after the 00:15Z gap is 00:20Z..00:45Z (row at 00:45Z).
    by_ts = feat_df.set_index("timestamp")
    assert pd.isna(by_ts.loc[pd.Timestamp("2026-11-01T00:30:00Z"), "occ_roll_mean_30m"])
    assert pd.isna(by_ts.loc[pd.Timestamp("2026-11-01T00:40:00Z"), "occ_roll_mean_30m"])
    assert by_ts.loc[pd.Timestamp("2026-11-01T00:45:00Z"), "occ_roll_mean_30m"] == pytest.approx(
        sum(range(13, 19)) / 6.0
    )


def test_historical_average_baseline_and_fallback():
    ts_train = pd.date_range("2026-11-01T00:00:00Z", periods=2, freq="1min", tz="UTC")
    # Two adjacent 1-minute timestamps (05:30 IST and 05:31 IST) that would both round to 5.5/5.52
    # or collide under coarse float rounding; integer (weekday, hour, minute) separates them cleanly.
    train_df = pd.DataFrame(
        [
            {
                "timestamp": ts_train[0],
                "zone_id": "ZONE-A",
                "occupied": 10,
            },
            {
                "timestamp": ts_train[1],
                "zone_id": "ZONE-A",
                "occupied": 20,
            },
        ]
    )
    baseline = HistoricalAverageBaseline().fit(train_df)

    # Query with t = 23:46Z Saturday -> target t + 15m = 00:01Z Sunday (weekday 6, hour 5, minute 31)
    eval_known = pd.DataFrame(
        [{"timestamp": pd.Timestamp("2026-11-07T23:46:00Z"), "zone_id": "ZONE-A"}]
    )
    pred_known = baseline.predict(eval_known, horizon_minutes=15)
    assert pred_known.iloc[0] == pytest.approx(20.0)

    # Query unseen (zone_id, weekday, hour, minute) bucket -> falls back to ZONE-A mean (15.0)
    eval_unseen = pd.DataFrame(
        [{"timestamp": pd.Timestamp("2026-11-08T10:00:00Z"), "zone_id": "ZONE-A"}]
    )
    pred_unseen = baseline.predict(eval_unseen, horizon_minutes=15)
    assert pred_unseen.iloc[0] == pytest.approx(15.0)


def test_same_time_last_week_baseline():
    df = _make_synthetic_dataset(days=10)
    train_df, test_df, _ = split_train_test_chronological(df, train_days=7)
    baseline = SameTimeLastWeekBaseline(df)

    sample = test_df[test_df["zone_id"] == "ZONE-A"].iloc[:3].copy()
    preds = baseline.predict(sample, horizon_minutes=30)

    for idx, row in sample.iterrows():
        expected_ts = row["timestamp"] + timedelta(minutes=30) - timedelta(days=7)
        expected_occ = df.loc[
            (df["zone_id"] == "ZONE-A") & (df["timestamp"] == expected_ts), "occupied"
        ].iloc[0]
        assert preds.loc[idx] == expected_occ
        assert expected_ts < train_df["timestamp"].max()


def test_metrics_computation():
    y_true = np.array([10.0, 20.0, 30.0])
    y_pred = np.array([12.0, 18.0, 34.0])
    metrics = compute_regression_metrics(y_true, y_pred)
    assert metrics["mae"] == pytest.approx((2 + 2 + 4) / 3)
    assert metrics["rmse"] == pytest.approx(math.sqrt((4 + 4 + 16) / 3))
    assert metrics["n_samples"] == 3

    with pytest.raises(ValueError):
        compute_regression_metrics(y_true, np.array([12.0, np.nan, 34.0]))


def test_missing_lightgbm_reports_clearly(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "lightgbm":
            raise ImportError("No module named 'lightgbm'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match="LightGBM is unavailable"):
        load_lightgbm()


def test_lightgbm_end_to_end_on_synthetic_data():
    df = _make_synthetic_dataset(days=14)
    _, _, split_ts = split_train_test_chronological(df, train_days=7)
    feat_df, feature_cols = build_feature_table(df, step_minutes=5)
    train_split, test_split = prepare_horizon_splits(feat_df, split_ts=split_ts, horizon_minutes=15)

    model = LightGBMHorizonModel(horizon_minutes=15, feature_columns=feature_cols).fit(train_split)
    preds = model.predict(test_split)

    assert len(preds) == len(test_split)
    assert preds.notna().all()
    assert (preds >= 0).all()
    assert (preds <= test_split["capacity"]).all()

