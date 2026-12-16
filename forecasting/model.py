"""LightGBM regression wrapper for multi-horizon occupancy forecasting."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from .features import target_column_name


def load_lightgbm():
    """Import LightGBM or fail explicitly without silent fallback."""
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise ImportError(
            "LightGBM is unavailable in the active Python environment. "
            "Install forecasting dependencies inside the project virtual environment "
            "(pip install -r forecasting/requirements.txt) rather than substituting another model."
        ) from exc
    return lgb


class LightGBMHorizonModel:
    """Trains and runs a LightGBM regressor for a single forecast horizon."""

    def __init__(
        self,
        horizon_minutes: int,
        feature_columns: Sequence[str],
        random_state: int = 42,
    ) -> None:
        self.horizon_minutes = horizon_minutes
        self.feature_columns = list(feature_columns)
        self.random_state = random_state
        self.model = None

    def fit(self, train_df: pd.DataFrame) -> "LightGBMHorizonModel":
        """Fit LightGBM on chronological training rows for this horizon."""
        lgb = load_lightgbm()
        target_col = target_column_name(self.horizon_minutes)

        x_train = train_df[self.feature_columns]
        y_train = train_df[target_col].to_numpy(dtype=float)

        self.model = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=self.random_state,
            n_jobs=1,
            verbosity=-1,
        )
        self.model.fit(x_train, y_train)
        return self

    def predict(self, df: pd.DataFrame) -> pd.Series:
        """Predict occupied slots and clip to valid [0, capacity] bounds."""
        if self.model is None:
            raise RuntimeError("LightGBMHorizonModel must be fit before calling predict.")

        raw_preds = self.model.predict(df[self.feature_columns])
        clipped = np.clip(raw_preds, 0.0, df["capacity"].to_numpy(dtype=float))
        return pd.Series(clipped, index=df.index, dtype=float)

