"""Data loading, validation, and chronological train-test splitting."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pandas as pd

from .config import DEFAULT_TRUTH_CSV, REQUIRED_COLUMNS, TRAIN_DAYS


def load_truth_dataset(csv_path: str | Path = DEFAULT_TRUTH_CSV) -> pd.DataFrame:
    """Load simulator truth.csv, validate schema, and sort chronologically per zone.

    Args:
        csv_path: Path to the simulator-generated ``truth.csv`` file.

    Returns:
        DataFrame sorted strictly by ``(zone_id, timestamp)`` with UTC timestamps.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Generate it first with: "
            "python -m backend.simulator.cli generate --days 14"
        )

    df = pd.read_csv(path)
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"truth.csv is missing required columns: {missing_cols}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values(["zone_id", "timestamp"], kind="mergesort").reset_index(drop=True)

    if df.duplicated(subset=["zone_id", "timestamp"]).any():
        raise ValueError("Duplicate (zone_id, timestamp) rows found in dataset.")

    return df


def chronological_split_timestamp(
    df: pd.DataFrame,
    train_days: int = TRAIN_DAYS,
) -> pd.Timestamp:
    """Compute the exclusive upper timestamp bound for the training period."""
    if train_days <= 0:
        raise ValueError("train_days must be a positive integer.")

    min_ts = df["timestamp"].min()
    max_ts = df["timestamp"].max()
    split_ts = min_ts + timedelta(days=train_days)

    if split_ts > max_ts:
        raise ValueError(
            f"Cannot split with train_days={train_days}: split timestamp {split_ts} "
            f"exceeds dataset max timestamp {max_ts}."
        )
    return split_ts


def split_train_test_chronological(
    df: pd.DataFrame,
    train_days: int = TRAIN_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Split a sorted dataset chronologically into training and test periods.

    Returns ``(train_df, test_df, split_ts)`` where ``train_df`` has
    ``timestamp < split_ts`` and ``test_df`` has ``timestamp >= split_ts``.
    """
    split_ts = chronological_split_timestamp(df, train_days=train_days)
    train_df = df[df["timestamp"] < split_ts].copy()
    test_df = df[df["timestamp"] >= split_ts].copy()
    return train_df, test_df, split_ts

