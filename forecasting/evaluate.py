"""Evaluation metrics (MAE and RMSE) and model comparison helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def compute_regression_metrics(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> dict[str, float]:
    """Compute MAE and RMSE after verifying there are no missing predictions."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    if len(y_true_arr) == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")
    if np.isnan(y_true_arr).any() or np.isnan(y_pred_arr).any():
        raise ValueError("Cannot compute metrics when y_true or y_pred contains NaN values.")

    return {
        "mae": float(mean_absolute_error(y_true_arr, y_pred_arr)),
        "rmse": float(root_mean_squared_error(y_true_arr, y_pred_arr)),
        "n_samples": int(len(y_true_arr)),
    }


def evaluate_predictions_table(
    eval_df: pd.DataFrame,
    target_col: str,
    predictions_by_model: dict[str, pd.Series],
    horizon_minutes: int,
) -> pd.DataFrame:
    """Return a DataFrame comparing MAE and RMSE across models for one horizon."""
    rows = []
    y_true = eval_df[target_col]
    for model_name, y_pred in predictions_by_model.items():
        metrics = compute_regression_metrics(y_true, y_pred)
        rows.append(
            {
                "horizon_min": horizon_minutes,
                "model": model_name,
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "n_samples": metrics["n_samples"],
            }
        )
    return pd.DataFrame(rows)


def evaluate_by_zone_table(
    eval_df: pd.DataFrame,
    target_col: str,
    predictions_by_model: dict[str, pd.Series],
    horizon_minutes: int,
) -> pd.DataFrame:
    """Return per-zone MAE and RMSE breakdown for one horizon."""
    rows = []
    for zone_id, zone_group in eval_df.groupby("zone_id", sort=True):
        y_true = zone_group[target_col]
        for model_name, full_pred in predictions_by_model.items():
            metrics = compute_regression_metrics(y_true, full_pred.loc[zone_group.index])
            rows.append(
                {
                    "horizon_min": horizon_minutes,
                    "zone_id": zone_id,
                    "model": model_name,
                    "mae": metrics["mae"],
                    "rmse": metrics["rmse"],
                    "n_samples": metrics["n_samples"],
                }
            )
    return pd.DataFrame(rows)

