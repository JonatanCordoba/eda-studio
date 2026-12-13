"""Modeling benchmarking for EDA Studio."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import BaseEstimator
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

from eda_studio.contracts import BenchmarkReport, TargetType, UndefinedStatistic
from eda_studio.data.schema import (
    column_series,
    is_numeric_feature,
    numeric_series,
    prepare_analysis_frame,
    validate_inputs,
)
from eda_studio.modeling.estimators import candidate_estimators
from eda_studio.modeling.metrics import binary_ranking, summarize_scores, undefined_score_aggregates
from eda_studio.modeling.metrics import scoring as metric_scoring
from eda_studio.modeling.preprocessing import make_hgb_preprocessor, make_preprocessor
from eda_studio.modeling.validation import CVSplitter, materialize_cv


def benchmark_candidates(
    df: pd.DataFrame,
    features: Sequence[str],
    target: str,
    target_type: TargetType,
    *,
    categorical_features: Sequence[str] | None = None,
    cv_splits: int = 5,
    random_state: int = 42,
    min_frequency: int | float = 0.01,
    max_categories: int = 100,
    tree_estimators: int = 200,
    cv: CVSplitter | None = None,
    groups: Sequence[object] | NDArray[np.generic] | None = None,
) -> BenchmarkReport:
    """Compare fixed baseline models using the exact same CV split strategy.

    All learned preprocessing lives inside the estimator Pipeline and is fit
    separately within each training fold. This is a baseline comparison, not a
    hyperparameter search. Supply a time-aware or group-aware ``cv`` splitter
    (and ``groups`` where required) when random folds do not reflect deployment.

    Classification ranking uses balanced accuracy. Binary tasks also include
    ROC-AUC and average precision; multiclass tasks include macro-F1.
    Regression reports MAE, RMSE, and R². Both fold-training and held-out-fold
    scores are returned so users can inspect generalization gaps; these are not
    final test-set estimates.
    """
    features, forced_cats = validate_inputs(df, features, target, target_type, categorical_features)
    _validate_options(cv_splits, tree_estimators, max_categories, min_frequency)

    X, y, valid_positions = prepare_analysis_frame(df, features, target, target_type)
    numeric_cols = [
        c for c in features if c not in forced_cats and is_numeric_feature(column_series(X, c))
    ]
    categorical_cols = [c for c in features if c not in numeric_cols]

    # Ensure each categorical column has one homogeneous representation and
    # preserve type identity before the fold-local encoders see the data.
    for col in categorical_cols:
        values = column_series(X, col)
        labels = values.map(_model_category, na_action="ignore").astype(object)
        X[col] = labels.where(values.notna(), np.nan)
    for col in numeric_cols:
        X[col] = numeric_series(column_series(X, col)).replace([np.inf, -np.inf], np.nan)

    cv, cv_indices = materialize_cv(
        df, X, y, target, target_type, valid_positions, cv_splits, random_state, cv, groups
    )
    undefined = _undefined_r2(y, cv_indices) if target_type == "regression" else {}

    preprocessor = make_preprocessor(
        numeric_cols,
        categorical_cols,
        min_frequency=min_frequency,
        max_categories=max_categories,
    )

    model_specs = candidate_estimators(
        target_type, numeric_cols, categorical_cols, tree_estimators, random_state
    )
    scoring = metric_scoring(target_type, y)

    rows: list[dict[str, Any]] = []
    score_findings: list[UndefinedStatistic] = []
    pipelines: dict[str, object] = {}
    for model_name, estimator in model_specs.items():
        model_preprocessor = preprocessor
        if model_name.startswith("HistGradientBoosting"):
            # HGB has native categorical split support. OrdinalEncoder produces
            # integer category IDs, and the boolean mask makes HGB treat them
            # as nominal categories rather than ordered numeric quantities.
            model_preprocessor = make_hgb_preprocessor(numeric_cols, categorical_cols)
        pipeline = Pipeline(
            steps=[
                ("preprocessor", model_preprocessor),
                ("model", estimator),
            ]
        )
        pipelines[model_name] = _parameter_value(pipeline)
        result = cross_validate(
            pipeline,
            X,
            y,
            cv=cv_indices,
            scoring=scoring,
            return_train_score=True,
            n_jobs=None,
            error_score="raise",
        )
        row = summarize_scores(model_name, result, scoring, undefined=undefined)
        rows.append(row)
        score_findings.extend(undefined_score_aggregates(row))

    scores = pd.DataFrame(rows)
    primary_metric = "Mean Balanced Accuracy" if target_type == "classification" else "Mean RMSE"
    scores = scores.sort_values(
        primary_metric,
        ascending=(target_type == "regression"),
        na_position="last",
    ).reset_index(drop=True)
    summary = {
        "target": target,
        "target_type": target_type,
        "n_rows": len(X),
        "n_features": len(features),
        "n_numeric_features": len(numeric_cols),
        "n_categorical_features": len(categorical_cols),
        "cv": type(cv).__name__,
        "cv_splits": len(cv_indices),
        "requested_cv_splits": cv_splits,
        "experiment_design": {
            **({"binary_ranking": ranking} if (ranking := binary_ranking(target_type, y)) else {}),
            "splitter": f"{type(cv).__module__}.{type(cv).__qualname__}",
            "folds_sha256": _fold_signature(valid_positions, cv_indices),
            "fold_sizes": [[len(train), len(test)] for train, test in cv_indices],
            "requested_cv_splits": cv_splits,
            "random_state": random_state,
            "tree_estimators": tree_estimators,
            "min_frequency": min_frequency,
            "max_categories": max_categories,
            "pipelines": pipelines,
            "software": _benchmark_software(),
        },
        "findings": (
            [
                {
                    "code": "reduced_folds",
                    "scope": "validation",
                    "severity": "info",
                    "support": len(cv_indices),
                    "reason": "Feasible fold count differs from request",
                }
            ]
            if len(cv_indices) < cv_splits
            else []
        )
        + [
            {
                "code": "constant_r2_target",
                "scope": partition,
                "severity": "info",
                "support": int(mask.sum()),
                "folds": (np.flatnonzero(mask) + 1).tolist(),
                "reason": "R² is undefined for a constant target within the fold partition",
            }
            for partition, mask in undefined.items()
            if mask.any()
        ]
        + score_findings,
        "identical_splits_for_all_models": True,
        "primary_metric": primary_metric,
        "selection_warning": "Baseline comparison only. Do not treat the top row as an unbiased final performance estimate if you use these same CV results to choose/tune a model.",
    }
    return BenchmarkReport(scores=scores, summary=summary)


def _model_category(value: object) -> str:
    """Tag nominal scalars without letting real labels overlap the imputation value."""
    return f"{type(value).__module__}.{type(value).__qualname__}:{value}"


def _benchmark_software() -> dict[str, str | dict[str, str]]:
    """Identify the installed runtime and EDA Studio code used for evaluation."""
    package = Path(__file__).resolve().parents[1]
    sources = (
        "data/schema.py",
        "modeling/benchmarking.py",
        "modeling/estimators.py",
        "modeling/metrics.py",
        "modeling/preprocessing.py",
        "modeling/validation.py",
    )
    return (
        {"python": python_version()}
        | {
            name: version(name)
            for name in ("eda-studio", "numpy", "pandas", "scikit-learn", "scipy", "joblib")
        }
        | {
            "source_sha256": {
                name: hashlib.sha256((package / name).read_bytes()).hexdigest() for name in sources
            }
        }
    )


def _fold_signature(
    valid_positions: NDArray[np.intp], folds: Sequence[tuple[NDArray[np.intp], NDArray[np.intp]]]
) -> str:
    """Fingerprint ordered train and test positions in the original dataset."""
    digest = hashlib.sha256()
    for train, test in folds:
        for partition in (train, test):
            digest.update(len(partition).to_bytes(8, "little"))
            digest.update(valid_positions[partition].astype("<i8", copy=False).tobytes())
    return digest.hexdigest()


def _parameter_value(value: object) -> object:
    """Encode constructor configuration for the fixed scikit-learn pipelines."""
    if isinstance(value, BaseEstimator):
        return {
            "class": f"{type(value).__module__}.{type(value).__qualname__}",
            "parameters": {k: _parameter_value(v) for k, v in value.get_params(deep=False).items()},
        }
    if isinstance(value, list | tuple):
        return [_parameter_value(item) for item in cast(Sequence[object], value)]
    if isinstance(value, type):
        return {"type": f"{value.__module__}.{value.__qualname__}"}
    if isinstance(value, float) and not math.isfinite(value):
        return {"float": str(value)}
    return value


def _undefined_r2(
    y: pd.Series[Any], folds: Sequence[tuple[NDArray[np.intp], NDArray[np.intp]]]
) -> dict[str, NDArray[np.bool_]]:
    """Identify partitions where scikit-learn's finite R² fallback must be discarded."""
    return {
        "train_r2": np.array([y.take(train).nunique() == 1 for train, _ in folds], dtype=bool),
        "test_r2": np.array([y.take(test).nunique() == 1 for _, test in folds], dtype=bool),
    }


def _validate_options(
    cv_splits: int, tree_estimators: int, max_categories: int, min_frequency: int | float
) -> None:
    """Reject invalid resource and encoder options before fitting."""
    if cv_splits < 2:
        raise ValueError("cv_splits must be >= 2.")
    if tree_estimators < 10:
        raise ValueError("tree_estimators must be >= 10.")
    if max_categories < 2:
        raise ValueError("max_categories must be >= 2.")
    _validate_min_frequency(min_frequency)


def _validate_min_frequency(min_frequency: object) -> None:
    """Reject invalid values from untyped callers as well as typed callers."""
    if isinstance(min_frequency, bool) or not isinstance(min_frequency, int | float):
        raise TypeError("min_frequency must be an integer count or a float fraction.")
    if isinstance(min_frequency, int) and min_frequency < 1:
        raise ValueError("Integer min_frequency must be >= 1.")
    if isinstance(min_frequency, float) and not 0.0 < min_frequency < 1.0:
        raise ValueError("Float min_frequency must be in the interval (0, 1).")
