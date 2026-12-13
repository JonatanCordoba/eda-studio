"""Verify reproducible estimator, preprocessing and scoring contracts."""

from __future__ import annotations

import math
from abc import abstractmethod
from typing import Protocol, cast

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from sklearn.base import BaseEstimator

from eda_studio.contracts import TargetType
from eda_studio.modeling.estimators import candidate_estimators
from eda_studio.modeling.metrics import scoring, summarize_scores, undefined_score_aggregates
from eda_studio.modeling.preprocessing import make_hgb_preprocessor, make_preprocessor


class ParameterizedEstimator(Protocol):
    """Public scikit-learn parameter inspection interface."""

    @abstractmethod
    def get_params(self, deep: bool = True) -> dict[str, object]:
        """Return constructor parameters including nested estimators."""


def _params(estimator: BaseEstimator) -> dict[str, object]:
    """Read public parameters through a narrow typed interface."""
    return cast(ParameterizedEstimator, estimator).get_params()


def _assert_parameters(estimator: BaseEstimator, expected: dict[str, object]) -> None:
    """Assert the explicitly selected reproducibility and modeling parameters."""
    actual = _params(estimator)
    assert {name: actual[name] for name in expected} == expected


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize(
    "numeric,categorical", [(["x", "z"], ["group"]), ([], ["group", "region"]), (["x"], [])]
)
def test_candidate_configuration(
    task: TargetType, numeric: list[str], categorical: list[str]
) -> None:
    """Preserve the baseline families, resource settings and HGB category routing."""
    classification = task == "classification"
    suffix = "Classifier" if classification else "Regressor"
    models = candidate_estimators(task, numeric, categorical, 37, 73)
    expected: dict[str, dict[str, object]] = {
        f"Dummy{suffix}": {"strategy": "prior" if classification else "mean"},
        "LogisticRegression" if classification else "Ridge": (
            {"max_iter": 2000, "class_weight": "balanced"} if classification else {"alpha": 1.0}
        ),
        f"RandomForest{suffix}": {
            "n_estimators": 37,
            "min_samples_leaf": 2,
            "n_jobs": -1,
            "random_state": 73,
        },
        f"ExtraTrees{suffix}": {
            "n_estimators": 37,
            "min_samples_leaf": 2,
            "n_jobs": -1,
            "random_state": 73,
        },
        f"HistGradientBoosting{suffix}": {
            "max_iter": 150,
            "learning_rate": 0.08,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 10,
            "l2_regularization": 1.0,
            "random_state": 73,
            "categorical_features": [False] * len(numeric) + [True] * len(categorical),
        },
    }
    if classification:
        for name in (
            "RandomForestClassifier",
            "ExtraTreesClassifier",
            "HistGradientBoostingClassifier",
        ):
            expected[name]["class_weight"] = "balanced"
    assert set(models) == set(expected)
    for name, parameters in expected.items():
        estimator = models[name]
        assert type(estimator).__name__ == name
        _assert_parameters(estimator, parameters)
        assert not hasattr(estimator, "n_features_in_")


@pytest.mark.parametrize(
    "numeric,categorical", [(["x", "z"], ["group"]), ([], ["group"]), (["x"], [])]
)
def test_preprocessing_configuration(numeric: list[str], categorical: list[str]) -> None:
    """Preserve column routing, imputation, sparse encoding and cardinality limits."""
    ordinary = make_preprocessor(numeric, categorical, min_frequency=3, max_categories=17)
    native = make_hgb_preprocessor(numeric, categorical)
    for transformer in (ordinary, native):
        params = _params(transformer)
        routes = cast(list[tuple[str, BaseEstimator, list[str]]], params["transformers"])
        expected_routes = [
            (name, columns)
            for name, columns in (("numeric", numeric), ("categorical", categorical))
            if columns
        ]
        assert [(name, columns) for name, _, columns in routes] == expected_routes
        assert params["remainder"] == "drop"
        assert not hasattr(transformer, "transformers_")
    _assert_parameters(native, {"sparse_threshold": 0.0})
    if numeric:
        _assert_parameters(
            ordinary,
            {
                "numeric__imputer__strategy": "median",
                "numeric__imputer__add_indicator": True,
                "numeric__imputer__keep_empty_features": True,
                "numeric__scaler__with_mean": False,
            },
        )
        _assert_parameters(
            native, {"numeric__strategy": "median", "numeric__keep_empty_features": True}
        )
    if categorical:
        imputation: dict[str, object] = {
            "categorical__imputer__strategy": "constant",
            "categorical__imputer__fill_value": "__MISSING__",
            "categorical__imputer__keep_empty_features": True,
        }
        _assert_parameters(
            ordinary,
            {
                **imputation,
                "categorical__onehot__handle_unknown": "infrequent_if_exist",
                "categorical__onehot__min_frequency": 3,
                "categorical__onehot__max_categories": 17,
                "categorical__onehot__sparse_output": True,
            },
        )
        _assert_parameters(
            native,
            {
                **imputation,
                "categorical__encoder__handle_unknown": "use_encoded_value",
                "categorical__encoder__unknown_value": -1,
                "categorical__encoder__max_categories": 255,
            },
        )


def test_scoring_definitions() -> None:
    """Require correct scorer names and binary versus multiclass eligibility."""
    base = {"balanced_accuracy": "balanced_accuracy", "f1_macro": "f1_macro"}
    binary = scoring("classification", pd.Series([0, 1, 0]))
    assert callable(binary.pop("roc_auc"))
    assert callable(binary.pop("average_precision"))
    assert binary == base
    assert scoring("classification", pd.Series([0, 1, 2])) == base
    assert scoring("classification", pd.Series([0, 0])) == base
    assert scoring("regression", pd.Series([0.1, 0.2])) == {
        "r2": "r2",
        "neg_mae": "neg_mean_absolute_error",
        "neg_rmse": "neg_root_mean_squared_error",
    }


@pytest.mark.parametrize(
    "metric,name,sign",
    [
        ("r2", "R2", 1),
        ("f1_macro", "F1 Macro", 1),
        ("neg_mae", "MAE", -1),
        ("neg_rmse", "RMSE", -1),
    ],
)
@pytest.mark.parametrize("missing", [False, True])
def test_score_summary_oracle(metric: str, name: str, sign: int, missing: bool) -> None:
    """Check mean, sample deviation, loss signs, gaps, failure counts and timing."""
    test_values = [sign * 0.2, sign * 0.4, np.nan if missing else sign * 0.6]
    train_values = [sign * 0.1, sign * 0.2, sign * 0.3]
    result: dict[str, NDArray[np.float64]] = {
        f"test_{metric}": np.array(test_values, dtype=np.float64),
        f"train_{metric}": np.array(train_values, dtype=np.float64),
        "fit_time": np.array([0.25, 0.5, 0.75], dtype=np.float64),
        "score_time": np.array([0.125, 0.25, 0.375], dtype=np.float64),
    }
    cv_mean = 0.3 if missing else 0.4
    expected: dict[str, object] = {
        "Model": "example",
        f"Mean {name}": cv_mean,
        f"Std {name}": math.sqrt(0.02) if missing else 0.2,
        f"Mean Train {name}": 0.2,
        f"Std Train {name}": 0.1,
        f"Train-CV Gap {name}": sign * (0.2 - cv_mean),
        "Mean Fit Time (s)": 0.5,
        "Mean Score Time (s)": 0.25,
        "Failed Folds": int(missing),
    }
    row = summarize_scores("example", result, {metric: metric})
    assert row.keys() == expected.keys()
    for key, value in expected.items():
        if isinstance(value, float):
            assert math.isclose(float(row[key]), value, rel_tol=1e-12, abs_tol=1e-12)
        else:
            assert row[key] == value


@pytest.mark.parametrize(
    "test,train",
    [
        ([np.nan, np.nan], [1.0, 2.0]),
        ([1.0, 2.0], [np.nan, np.nan]),
        ([1.0, np.nan], [2.0, np.nan]),
        ([np.nan, np.nan], [np.nan, np.nan]),
        ([1.0, np.inf], [2.0, -np.inf]),
        ([np.inf, -np.inf], [np.nan, np.inf]),
    ],
)
def test_undefined_score_summary(test: list[float], train: list[float]) -> None:
    """Distinguish undefined means, sample deviations and train-validation gaps."""
    result: dict[str, NDArray[np.float64]] = {
        "test_r2": np.array(test, dtype=np.float64),
        "train_r2": np.array(train, dtype=np.float64),
        "fit_time": np.array([0.1, 0.3], dtype=np.float64),
        "score_time": np.array([0.2, 0.4], dtype=np.float64),
    }
    row = summarize_scores("example", result, {"r2": "r2"})
    for prefix, values in (("", test), ("Train ", train)):
        finite = [value for value in values if math.isfinite(value)]
        mean = float(row[f"Mean {prefix}R2"])
        deviation = float(row[f"Std {prefix}R2"])
        if finite:
            assert math.isclose(mean, sum(finite) / len(finite))
        else:
            assert math.isnan(mean)
        if len(finite) < 2:
            assert math.isnan(deviation)
        else:
            assert math.isclose(deviation, math.sqrt(0.5))
    if math.isnan(float(row["Mean R2"])) or math.isnan(float(row["Mean Train R2"])):
        assert math.isnan(float(row["Train-CV Gap R2"]))
    else:
        assert math.isclose(float(row["Train-CV Gap R2"]), 1.0)
    assert row["Failed Folds"] == sum(not math.isfinite(value) for value in test)


@pytest.mark.parametrize("distinct_loss", [False, True])
def test_score_summary_counts_secondary_metric_failures_once_per_fold(distinct_loss: bool) -> None:
    """Count the union of failing folds across the secondary scores."""
    defined = np.array([0.25, 0.75], dtype=np.float64)
    incomplete = np.array([np.nan, 0.75], dtype=np.float64)
    result = {
        "fit_time": defined,
        "score_time": defined,
        "test_balanced_accuracy": defined,
        "train_balanced_accuracy": defined,
        "test_f1_macro": incomplete,
        "train_f1_macro": defined,
        "test_roc_auc": np.array([0.25, np.nan]) if distinct_loss else incomplete,
        "train_roc_auc": defined,
    }
    metrics = {name: name for name in ("balanced_accuracy", "f1_macro", "roc_auc")}
    row = summarize_scores("example", result, metrics)
    assert row["Failed Folds"] == (2 if distinct_loss else 1)
    assert row["Mean Balanced Accuracy"] == 0.5
    assert row["Mean F1 Macro"] == 0.75
    assert math.isnan(row["Std F1 Macro"])


def test_expected_undefined_metric_is_distinct_from_a_failed_fold() -> None:
    """Ignore known undefined R² while still recording an unavailable secondary loss."""
    timing = np.array([0.1, 0.2, 0.3])
    row = summarize_scores(
        "example",
        {
            "fit_time": timing,
            "score_time": timing,
            "test_r2": np.array([np.nan, -2.0, -1.0]),
            "train_r2": np.array([1.0, 0.5, 0.5]),
            "test_neg_mae": np.array([-1.0, np.nan, -3.0]),
            "train_neg_mae": np.array([-0.5, -0.5, -0.5]),
        },
        {"r2": "r2", "neg_mae": "neg_mean_absolute_error"},
        undefined={
            "test_r2": np.array([True, False, False]),
            "train_r2": np.array([True, False, False]),
        },
    )
    assert row["Failed Folds"] == 1
    assert row["Mean R2"] == -1.5
    assert row["Mean Train R2"] == 0.5
    assert row["Mean MAE"] == 2.0


class DenseTransformer(Protocol):
    """Public fit and transform interface for dense preprocessing output."""

    @abstractmethod
    def fit(self, X: pd.DataFrame) -> object:
        """Fit on training rows only."""

    @abstractmethod
    def transform(self, X: pd.DataFrame) -> NDArray[np.float64]:
        """Transform rows using the fitted training statistics."""


def test_native_preprocessing_training_only() -> None:
    """Use training medians and vocabulary; discard unselected columns."""
    train = pd.DataFrame({"x": [1.0, 3.0, 5.0, np.nan], "group": ["a", "a", "b", np.nan]})
    held_out = pd.DataFrame(
        {"x": [np.nan, 1000.0, 2.0], "group": ["unseen", "a", np.nan], "ignored": [1, 2, 3]}
    )
    transform = cast(DenseTransformer, make_hgb_preprocessor(["x"], ["group"]))
    transform.fit(train)
    output = transform.transform(held_out)
    assert output.shape == (3, 2)
    assert output.tolist() == [[3.0, -1.0], [1000.0, 1.0], [2.0, 0.0]]
    assert transform.transform(held_out.head(1)).tolist() == [[3.0, -1.0]]


def test_numeric_preprocessing_training_only() -> None:
    """Verify median imputation, uncentered scaling and missing indicators."""
    train = pd.DataFrame({"x": [1.0, 3.0, 5.0, np.nan]})
    held_out = pd.DataFrame({"x": [np.nan, 1000.0], "ignored": [7, 8]})
    transform = cast(
        DenseTransformer, make_preprocessor(["x"], [], min_frequency=2, max_categories=17)
    )
    transform.fit(train)
    output = transform.transform(held_out)
    assert output.shape == (2, 2)
    assert math.isclose(float(output[0, 0]), 3.0 / math.sqrt(2.0))
    assert math.isclose(float(output[0, 1]), 4.0 / math.sqrt(3.0))
    assert math.isclose(float(output[1, 0]), 1000.0 / math.sqrt(2.0))
    assert float(output[1, 1]) == 0.0


def test_undefined_score_evidence_distinguishes_zero_one_and_missing() -> None:
    """Report fold support independently for spread, mean and partition comparisons."""
    row = {
        "Model": "baseline",
        "Mean MAE": 0.0,
        "Std MAE": np.nan,
        "Mean R2": np.nan,
        "Std R2": np.nan,
        "Train-CV Gap R2": np.nan,
        "Train-CV Gap MAE": 0.0,
    }
    expected = [
        ("Std MAE", "insufficient_defined_folds", 1),
        ("Mean R2", "no_defined_folds", 0),
        ("Std R2", "insufficient_defined_folds", 0),
        ("Train-CV Gap R2", "undefined_partition_comparison", 0),
    ]
    assert undefined_score_aggregates(row) == [
        {
            "metric": metric,
            "scope": "baseline",
            "severity": "info",
            "code": code,
            "support": support,
        }
        for metric, code, support in expected
    ]
