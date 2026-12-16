"""Baseline models for parking occupancy forecasting."""

from __future__ import annotations

from datetime import timedelta

import pandas as pd

from .config import TZ_OFFSET_HOURS


class HistoricalAverageBaseline:
    """Predicts future occupancy using training-set mean per (zone_id, weekday, hour, minute).

    Uses integer local-time ``(weekday, hour, minute)`` keys derived from UTC
    timestamps to avoid floating-point rounding mismatches. If a specific bucket
    is missing from training data, falls back to that zone's training mean.
    """

    def __init__(self, tz_offset_hours: float = TZ_OFFSET_HOURS) -> None:
        self.tz_offset_hours = tz_offset_hours
        self._bucket_means: pd.Series | None = None
        self._zone_means: pd.Series | None = None
        self._global_mean: float | None = None

    def _local_calendar_keys(
        self,
        timestamps: pd.Series,
        horizon_minutes: int = 0,
    ) -> tuple[pd.Series, pd.Series, pd.Series]:
        """Return integer (weekday, hour, minute) keys in local time."""
        local_ts = (
            timestamps
            + timedelta(minutes=horizon_minutes)
            + timedelta(hours=self.tz_offset_hours)
        )
        return local_ts.dt.weekday, local_ts.dt.hour, local_ts.dt.minute

    def fit(self, train_df: pd.DataFrame) -> "HistoricalAverageBaseline":
        """Fit lookup tables strictly on training rows."""
        if train_df.empty:
            raise ValueError("Cannot fit HistoricalAverageBaseline on an empty DataFrame.")

        weekday, hour, minute = self._local_calendar_keys(train_df["timestamp"])
        bucket_index = [
            train_df["zone_id"].to_numpy(),
            weekday.to_numpy(),
            hour.to_numpy(),
            minute.to_numpy(),
        ]
        self._bucket_means = train_df["occupied"].groupby(bucket_index, sort=False).mean()
        self._bucket_means.index.names = ["zone_id", "weekday", "hour", "minute"]
        self._zone_means = train_df.groupby("zone_id", sort=False)["occupied"].mean()
        self._global_mean = float(train_df["occupied"].mean())
        return self

    def predict(self, df: pd.DataFrame, horizon_minutes: int) -> pd.Series:
        """Predict occupancy at t + horizon_minutes using integer local-time buckets."""
        if self._bucket_means is None or self._zone_means is None or self._global_mean is None:
            raise RuntimeError("HistoricalAverageBaseline must be fit before calling predict.")

        target_weekday, target_hour, target_minute = self._local_calendar_keys(
            df["timestamp"],
            horizon_minutes=horizon_minutes,
        )

        lookup_keys = pd.MultiIndex.from_arrays(
            [
                df["zone_id"].to_numpy(),
                target_weekday.to_numpy(),
                target_hour.to_numpy(),
                target_minute.to_numpy(),
            ],
            names=["zone_id", "weekday", "hour", "minute"],
        )
        bucket_preds = self._bucket_means.reindex(lookup_keys).to_numpy(dtype=float)
        zone_preds = df["zone_id"].map(self._zone_means).fillna(self._global_mean).to_numpy(dtype=float)

        preds = pd.Series(bucket_preds, index=df.index, dtype=float)
        return preds.fillna(pd.Series(zone_preds, index=df.index, dtype=float))


class SameTimeLastWeekBaseline:
    """Predicts occupied(t + horizon) using observed occupied(t + horizon - 7 days)."""

    def __init__(self, history_df: pd.DataFrame) -> None:
        if history_df.empty:
            raise ValueError("history_df cannot be empty for SameTimeLastWeekBaseline.")
        sorted_hist = history_df.sort_values(["zone_id", "timestamp"], kind="mergesort")
        self._lookup = sorted_hist.set_index(["zone_id", "timestamp"])["occupied"]

    def predict(self, df: pd.DataFrame, horizon_minutes: int) -> pd.Series:
        """Look up exact zone occupancy 7 days prior to target time t + horizon."""
        target_ts = df["timestamp"] + timedelta(minutes=horizon_minutes)
        last_week_ts = target_ts - timedelta(days=7)

        if (last_week_ts > df["timestamp"]).any():
            raise ValueError(
                "Forecast horizon exceeds 7 days; same-time-last-week lookup would "
                "require data after the forecast origin."
            )

        lookup_keys = pd.MultiIndex.from_arrays(
            [df["zone_id"].to_numpy(), last_week_ts.to_numpy()],
            names=["zone_id", "timestamp"],
        )
        preds = self._lookup.reindex(lookup_keys).to_numpy(dtype=float)
        return pd.Series(preds, index=df.index, dtype=float)

