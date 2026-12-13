"""Modeling metrics for EDA Studio."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import BaseEstimator
from sklearn.metrics import average_precision_score, make_scorer, roc_auc_score

from eda_studio.contracts import TargetType, UndefinedStatistic

type Scorer = Callable[[BaseEstimator, pd.DataFrame, pd.Series[Any]], float]
_RESPONSE = ("decision_function", "predict_proba")


def binary_ranking(target_type: TargetType, y: pd.Series[Any]) -> dict[str, object]:
    """Bind the technical default to the higher ordered label, independent of frequency."""
    if target_type != "classification" or y.nunique() != 2:
        return {}
    return {
        "positive_class": max(y.dropna().tolist()),
        "convention": "higher ordered class (technical default)",
        "response_priority": list(_RESPONSE),
    }


def _binary_auc(
    y: pd.Series[Any], scores: NDArray[np.float64], *, pos_label: str | int | float
) -> float:
    """Evaluate ROC-AUC against the same event as AP, after scorer orientation."""
    return roc_auc_score(y.eq(pos_label).to_numpy(dtype=bool), scores)


def scoring(target_type: TargetType, y: pd.Series[Any]) -> dict[str, str | Scorer]:
    """Use the estimator's fitted class order for probability and margin orientation."""
    if target_type == "classification":
        scoring: dict[str, str | Scorer] = {
            "balanced_accuracy": "balanced_accuracy",
            "f1_macro": "f1_macro",
        }
        if ranking := binary_ranking(target_type, y):
            for name, metric in (
                ("roc_auc", _binary_auc),
                ("average_precision", average_precision_score),
            ):
                scoring[name] = make_scorer(
                    metric, response_method=_RESPONSE, pos_label=ranking["positive_class"]
                )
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
    model_name: str,
    result: dict[str, NDArray[np.float64]],
    scoring: Mapping[str, str | Scorer],
    *,
    undefined: Mapping[str, NDArray[np.bool_]] | None = None,
) -> dict[str, Any]:
    """Aggregate defined scores and count unexpected failures on held-out folds."""
    row: dict[str, Any] = {"Model": model_name}
    declared_undefined = undefined or {}
    failed = np.zeros_like(result["fit_time"], dtype=bool)
    for metric in scoring:
        test_key = f"test_{metric}"
        test_undefined = declared_undefined.get(test_key, False)
        values = _finite_scores(result[test_key])
        failed |= ~np.isfinite(values) & np.logical_not(test_undefined)
        values = np.where(test_undefined, np.nan, values)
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

        train_key = f"train_{metric}"
        train_values = _finite_scores(result[train_key])
        train_values = np.where(declared_undefined.get(train_key, False), np.nan, train_values)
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
    row["Failed Folds"] = int(np.count_nonzero(failed))
    return row


def undefined_score_aggregates(row: Mapping[str, Any]) -> list[UndefinedStatistic]:
    """Reason-code null score aggregates without changing the benchmark score table."""
    findings: list[UndefinedStatistic] = []
    for label, value in row.items():
        if not pd.isna(value):
            continue
        if label.startswith("Std "):
            code = "insufficient_defined_folds"
            mean = row[label.replace("Std ", "Mean ", 1)]
            support = 0 if pd.isna(mean) else 1
        elif label.startswith("Train-CV Gap "):
            code = "undefined_partition_comparison"
            support = 0
        else:
            code = "no_defined_folds"
            support = 0
        findings.append(
            {
                "code": code,
                "scope": str(row["Model"]),
                "severity": "info",
                "metric": label,
                "support": support,
            }
        )
    return findings
