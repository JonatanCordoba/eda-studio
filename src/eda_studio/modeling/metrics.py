"""Modeling metrics for EDA Studio."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from eda_studio.contracts import TargetType


def scoring(target_type: TargetType, y: pd.Series[Any]) -> dict[str, str]:
    """Return the existing task-specific scikit-learn score definitions."""
    if target_type == "classification":
        scoring = {"balanced_accuracy": "balanced_accuracy", "f1_macro": "f1_macro"}
        if y.nunique() == 2:
            scoring.update({"roc_auc": "roc_auc", "average_precision": "average_precision"})
        return scoring
    return {
        "r2": "r2",
        "neg_mae": "neg_mean_absolute_error",
        "neg_rmse": "neg_root_mean_squared_error",
    }


def _finite_scores(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Represent failed or undefined folds uniformly as NaN for aggregation."""
    floats = np.asarray(values, dtype=float)
    return np.where(np.isfinite(floats), floats, np.nan)


def summarize_scores(
    model_name: str, result: dict[str, NDArray[np.float64]], scoring: dict[str, str]
) -> dict[str, Any]:
    """Summarize held-out and training scores using the existing metric names."""
    row: dict[str, Any] = {"Model": model_name}
    for metric in scoring:
        values = _finite_scores(result[f"test_{metric}"])
        # sklearn's regression loss scorers are negated; report familiar,
        # positive MAE/RMSE values to users.
        if metric in ("neg_mae", "neg_rmse"):
            values = -values
            output_name = "MAE" if metric == "neg_mae" else "RMSE"
        else:
            output_name = metric.replace("_", " ").title()
        row[f"Mean {output_name}"] = (
            float(np.nanmean(values)) if np.isfinite(values).any() else np.nan
        )
        row[f"Std {output_name}"] = (
            float(np.nanstd(values, ddof=1)) if np.isfinite(values).sum() > 1 else np.nan
        )

        train_values = _finite_scores(result[f"train_{metric}"])
        if metric in ("neg_mae", "neg_rmse"):
            train_values = -train_values
        train_mean = float(np.nanmean(train_values)) if np.isfinite(train_values).any() else np.nan
        row[f"Mean Train {output_name}"] = train_mean
        row[f"Std Train {output_name}"] = (
            float(np.nanstd(train_values, ddof=1))
            if np.isfinite(train_values).sum() > 1
            else np.nan
        )
        cv_mean = row[f"Mean {output_name}"]
        # Positive gap means the training folds score better than held-out folds.
        # For loss metrics, larger held-out error is the positive direction.
        if np.isfinite(train_mean) and np.isfinite(cv_mean):
            gap = (
                (cv_mean - train_mean) if output_name in ("MAE", "RMSE") else (train_mean - cv_mean)
            )
        else:
            gap = np.nan
        row[f"Train-CV Gap {output_name}"] = float(gap) if np.isfinite(gap) else np.nan
    row["Mean Fit Time (s)"] = float(np.nanmean(result["fit_time"]))
    row["Mean Score Time (s)"] = float(np.nanmean(result["score_time"]))
    row["Failed Folds"] = int(
        np.count_nonzero(
            ~np.isfinite(np.asarray(result[f"test_{next(iter(scoring))}"], dtype=float))
        )
    )
    return row
