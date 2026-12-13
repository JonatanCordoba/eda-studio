"""Exercise public validation and fold feasibility contracts on synthetic data."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from hashlib import sha256
from importlib.metadata import version
from io import StringIO
from math import inf, isclose, nan, nextafter, sqrt
from re import escape
from struct import pack
from typing import Any, Protocol, TypedDict, cast

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, TimeSeriesSplit
from sklearn.pipeline import Pipeline

from eda_studio.contracts import TargetType
from eda_studio.data.schema import (
    column_series,
    prepare_analysis_frame,
    require_series,
    validate_inputs,
)
from eda_studio.data.sources import read_csv_stream
from eda_studio.modeling.benchmarking import benchmark_candidates
from eda_studio.modeling.metrics import scoring, summarize_scores
from eda_studio.modeling.validation import CVSplitter, materialize_cv, validate_folds


@pytest.fixture
def frame() -> pd.DataFrame:
    """Supply two predictors and a balanced target."""
    return pd.DataFrame({"x": list(range(12)), "z": [0, 1] * 6, "target": [0, 1] * 6})


@pytest.mark.parametrize(
    ("features", "target", "task", "cats", "message"),
    [
        (["x"], "", "classification", None, "target must be a non-empty column name."),
        (["x"], "absent", "classification", None, "Target column 'absent' is not present in df."),
        (["x"], "target", "unknown", None, "target_type must be 'classification' or 'regression'."),
        ([], "target", "classification", None, "At least one feature must be supplied."),
        (["x", "x"], "target", "classification", None, "features contains duplicate column names."),
        (["target"], "target", "classification", None, "target must not also appear in features."),
        (
            ["x"],
            "target",
            "classification",
            ["z"],
            "categorical_features must be a subset of features; invalid: ['z']",
        ),
        (
            ["absent"],
            "target",
            "classification",
            None,
            "Feature columns not found in df: ['absent']",
        ),
    ],
)
def test_invalid_schema(
    frame: pd.DataFrame,
    features: list[str],
    target: str,
    task: str,
    cats: list[str] | None,
    message: str,
) -> None:
    """Reject invalid predictor, target and semantic selections before analysis."""
    with pytest.raises(ValueError, match=rf"^{escape(message)}$"):
        validate_inputs(frame, features, target, cast(TargetType, task), cats)


def test_runtime_schema_rejects_untyped_input(frame: pd.DataFrame) -> None:
    """Enforce the public input contract for callers without static type checking."""
    with pytest.raises(TypeError, match=r"^df must be a pandas DataFrame\.$"):
        validate_inputs(cast(pd.DataFrame, object()), ["x"], "target", "classification")
    with pytest.raises(ValueError, match=r"^df must have unique column names\.$"):
        validate_inputs(pd.concat([frame, frame[["x"]]], axis=1), ["x"], "target", "classification")
    with pytest.raises(
        TypeError, match=r"^features must be a sequence of column names, not a single string\.$"
    ):
        validate_inputs(frame, "x", "target", "classification")
    with pytest.raises(
        TypeError,
        match=r"^categorical_features must be a sequence of column names, not a single string\.$",
    ):
        validate_inputs(frame, ["x"], "target", "classification", "x")
    with pytest.raises(ValueError, match="At least 4 rows"):
        prepare_analysis_frame(frame.head(3), ["x"], "target", "classification")
    with pytest.raises(ValueError, match=r"^Dataset is empty$"):
        read_csv_stream(StringIO("x,target\n"))


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"cv_splits": 1}, ValueError, "cv_splits must be >= 2."),
        ({"tree_estimators": 9}, ValueError, "tree_estimators must be >= 10."),
        ({"max_categories": 1}, ValueError, "max_categories must be >= 2."),
    ],
)
def test_benchmark_rejects_invalid_options(
    frame: pd.DataFrame, options: dict[str, Any], error: type[Exception], message: str
) -> None:
    """Reject bad CV and encoder settings before any estimator fit."""
    with pytest.raises(error, match=f"^{escape(message)}$"):
        benchmark_candidates(frame, ["x"], "target", "classification", **options)


FLOAT_FREQUENCY_ERROR = "Float min_frequency must be in the interval (0, 1)."
FREQUENCY_TYPE_ERROR = "min_frequency must be an integer count or a float fraction."


@pytest.mark.parametrize("categorical", [False, True], ids=["numeric-only", "categorical"])
@pytest.mark.parametrize(
    ("frequency", "error", "message"),
    [
        pytest.param(0, ValueError, "Integer min_frequency must be >= 1.", id="zero-count"),
        pytest.param(-1, ValueError, "Integer min_frequency must be >= 1.", id="negative-count"),
        pytest.param(0.0, ValueError, FLOAT_FREQUENCY_ERROR, id="zero-fraction"),
        pytest.param(-0.1, ValueError, FLOAT_FREQUENCY_ERROR, id="negative-fraction"),
        pytest.param(1.0, ValueError, FLOAT_FREQUENCY_ERROR, id="upper-boundary"),
        pytest.param(nextafter(1.0, inf), ValueError, FLOAT_FREQUENCY_ERROR, id="above-boundary"),
        pytest.param(nan, ValueError, FLOAT_FREQUENCY_ERROR, id="nan"),
        pytest.param(inf, ValueError, FLOAT_FREQUENCY_ERROR, id="positive-infinity"),
        pytest.param(-inf, ValueError, FLOAT_FREQUENCY_ERROR, id="negative-infinity"),
        pytest.param(True, TypeError, FREQUENCY_TYPE_ERROR, id="true"),
        pytest.param(False, TypeError, FREQUENCY_TYPE_ERROR, id="false"),
        pytest.param("0.5", TypeError, FREQUENCY_TYPE_ERROR, id="string"),
        pytest.param(None, TypeError, FREQUENCY_TYPE_ERROR, id="none"),
    ],
)
def test_benchmark_rejects_invalid_frequency_before_cv(
    frame: pd.DataFrame,
    categorical: bool,
    frequency: object,
    error: type[Exception],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject invalid frequencies before fold materialization or estimator work."""

    def unexpected(*args: object, **kwargs: object) -> None:
        """Fail if validation reaches fold or estimator work."""
        pytest.fail("Benchmark started fold or estimator work for an invalid min_frequency")

    for name in ("materialize_cv", "candidate_estimators", "cross_validate"):
        monkeypatch.setattr(f"eda_studio.modeling.benchmarking.{name}", unexpected)
    features = ["x", "z"] if categorical else ["x"]
    with pytest.raises(error, match=f"^{escape(message)}$"):
        benchmark_candidates(
            frame,
            features,
            "target",
            "classification",
            categorical_features=["z"] if categorical else None,
            min_frequency=cast(int | float, frequency),
        )


class FrequencyOptions(TypedDict, total=False):
    """Represent an omitted or explicitly supplied benchmark frequency."""

    min_frequency: int | float


@pytest.mark.parametrize("categorical", [False, True], ids=["numeric-only", "categorical"])
@pytest.mark.parametrize(
    ("options", "expected"),
    [
        pytest.param({}, 0.01, id="default"),
        pytest.param({"min_frequency": 1}, 1, id="one-count"),
        pytest.param({"min_frequency": 0.5}, 0.5, id="fraction"),
        pytest.param({"min_frequency": nextafter(1.0, 0.0)}, nextafter(1.0, 0.0), id="below-one"),
        pytest.param({"min_frequency": nextafter(0.0, 1.0)}, nextafter(0.0, 1.0), id="above-zero"),
    ],
)
def test_benchmark_preserves_supported_frequency_options(
    frame: pd.DataFrame, categorical: bool, options: FrequencyOptions, expected: int | float
) -> None:
    """Run both real pipelines and preserve the exact value and type in experiment design."""
    report = benchmark_candidates(
        frame,
        ["x", "z"] if categorical else ["x"],
        "target",
        "classification",
        categorical_features=["z"] if categorical else None,
        cv_splits=2,
        tree_estimators=10,
        max_categories=2,
        **options,
    )
    design = report.summary["experiment_design"]
    assert design["max_categories"] == 2
    assert design["min_frequency"] == expected
    assert type(design["min_frequency"]) is type(expected)
    assert report.summary["n_categorical_features"] == int(categorical)
    assert len(report.scores) > 1
    assert column_series(report.scores, "Failed Folds").eq(0).all()


class FixedSplitter:
    """Supply controlled folds to test invariants, not splitter internals."""

    def __init__(self, folds: list[tuple[NDArray[np.intp], NDArray[np.intp]]]) -> None:
        """Store the explicit partitions."""
        self.folds = folds

    def split(
        self, X: pd.DataFrame, y: pd.Series[Any], /
    ) -> Iterable[tuple[NDArray[np.intp], NDArray[np.intp]]]:
        """Return the requested partitions."""
        return iter(self.folds)


class ReversedTimeSplitter(TimeSeriesSplit):
    """Represent a faulty chronological splitter with future training rows."""

    def split(
        self,
        X: pd.DataFrame,
        y: pd.Series[Any] | None = None,
        groups: NDArray[np.generic] | None = None,
    ) -> Iterator[tuple[NDArray[np.intp], NDArray[np.intp]]]:
        """Yield disjoint but temporally reversed folds."""
        yield np.array([4, 5, 6, 7], dtype=np.intp), np.array([0, 1], dtype=np.intp)
        yield np.array([8, 9, 10, 11], dtype=np.intp), np.array([2, 3], dtype=np.intp)


def test_cv_group_alignment(frame: pd.DataFrame) -> None:
    """Align groups after filtering missing targets and reject invalid group arrays."""
    frame.loc[0, "target"] = np.nan
    X, y, positions = prepare_analysis_frame(frame, ["x"], "target", "classification")
    groups = [i // 4 for i in range(12)]
    retained = groups[1:]
    for labels in (groups, retained):
        _, folds = materialize_cv(
            frame,
            X,
            y,
            "target",
            "classification",
            positions,
            3,
            42,
            GroupKFold(n_splits=3),
            labels,
        )
        assert len(folds) == 3
        for train, test in folds:
            train_groups: set[int] = {retained[int(i)] for i in train}
            test_groups: set[int] = {retained[int(i)] for i in test}
            assert train_groups.isdisjoint(test_groups)
    with pytest.raises(
        ValueError,
        match=f"^{escape('groups must have one value per original row or one value per row remaining after invalid targets are removed.')}$",
    ):
        materialize_cv(
            frame, X, y, "target", "classification", positions, 3, 42, GroupKFold(n_splits=3), [0]
        )
    with pytest.raises(
        ValueError,
        match=f"^{escape('groups contains missing values after target-row filtering.')}$",
    ):
        materialize_cv(
            frame,
            X,
            y,
            "target",
            "classification",
            positions,
            3,
            42,
            GroupKFold(n_splits=3),
            [None, *retained[1:]],
        )
    with pytest.raises(
        ValueError, match=f"^{escape('Groups require an explicit group-aware splitter.')}$"
    ):
        materialize_cv(frame, X, y, "target", "classification", positions, 3, 42, None, retained)


def test_cv_class_support_and_temporal_order(frame: pd.DataFrame) -> None:
    """Reject folds without class support, sufficient regression rows or chronology."""
    X, y, positions = prepare_analysis_frame(frame, ["x"], "target", "classification")
    even = np.arange(0, 12, 2, dtype=np.intp)
    odd = np.arange(1, 12, 2, dtype=np.intp)
    bad = FixedSplitter([(even, odd), (odd, even)])
    with pytest.raises(
        ValueError, match=f"^{escape('Every classification fold needs support for every class.')}$"
    ):
        materialize_cv(frame, X, y, "target", "classification", positions, 2, 42, bad, None)
    complete = np.array([0, 1, 2, 3], dtype=np.intp)
    single_class = np.array([4, 6, 8, 10], dtype=np.intp)
    valid_fold = (complete, np.array([4, 5, 6, 7], dtype=np.intp))
    for fold in ((complete, single_class), (single_class, complete)):
        splitter = FixedSplitter([fold, valid_fold])
        with pytest.raises(
            ValueError,
            match=f"^{escape('Every classification fold needs support for every class.')}$",
        ):
            materialize_cv(
                frame, X, y, "target", "classification", positions, 2, 42, splitter, None
            )
    short = FixedSplitter([(even, odd[:1]), (odd, even[:1])])
    with pytest.raises(
        ValueError, match=f"^{escape('Regression R² requires at least two rows in each fold.')}$"
    ):
        materialize_cv(frame, X, y, "target", "regression", positions, 2, 42, short, None)
    with pytest.raises(ValueError, match=f"^{escape('Temporal fold violates row ordering.')}$"):
        materialize_cv(
            frame,
            X,
            y,
            "target",
            "classification",
            positions,
            2,
            42,
            ReversedTimeSplitter(n_splits=2),
            None,
        )
    with pytest.raises(
        TypeError,
        match=f"^{escape('cv must be a scikit-learn-compatible splitter with a split method.')}$",
    ):
        materialize_cv(
            frame,
            X,
            y,
            "target",
            "classification",
            positions,
            2,
            42,
            cast(CVSplitter, object()),
            None,
        )
    with pytest.raises(ValueError, match="Invalid fold indices"):
        validate_folds([(np.array([], dtype=np.intp), odd), (odd, even)], 12, None)


def test_rare_numeric_classes_include_task_hint() -> None:
    """Explain why continuous labels cannot support stratified classification."""
    frame = pd.DataFrame({"x": list(range(6)), "target": list(range(6))})
    X, y, positions = prepare_analysis_frame(frame, ["x"], "target", "classification")
    with pytest.raises(ValueError, match="continuous target") as error:
        materialize_cv(frame, X, y, "target", "classification", positions, 2, 42, None, None)
    assert "6 unique values among 6 valid rows (100.0%)" in str(error.value)
    assert "--task regression to the CLI" in str(error.value)


def test_class_support_summary_lists_at_most_five_unsupported_classes() -> None:
    """Report informative examples without listing eligible groups or every rare label."""
    unsupported = [f"rare-{i}" for i in range(7)]
    target = [*unsupported, "eligible", "eligible", *(["common"] * 12)]
    frame = pd.DataFrame({"x": range(len(target)), "target": target})
    X, y, positions = prepare_analysis_frame(frame, ["x"], "target", "classification")
    with pytest.raises(ValueError, match=r"^Stratified classification CV cannot run") as error:
        materialize_cv(frame, X, y, "target", "classification", positions, 2, 42, None, None)
    message = str(error.value)
    examples = message.split("(rarest classes: ", 1)[1].split(").", 1)[0].split(", ")
    assert len(set(examples)) == len(examples) == 5
    assert set(examples) <= {f"{label!r}: 1" for label in unsupported}
    assert (
        "Every class needs at least 2 observations. Choose the correct target, "
        "merge rare labels only when they are semantically equivalent, or collect more observations."
    ) in message
    assert "only when they are semantically equivalent" in message
    assert message.endswith("or collect more observations.")


def test_numeric_classes_at_the_unique_share_boundary_keep_classification_guidance() -> None:
    """A numeric label with 50% distinct values does not trigger the regression hint."""
    frame = pd.DataFrame({"x": range(8), "target": [0, 0, 0, 0, 1, 1, 2, 3]})
    X, y, positions = prepare_analysis_frame(frame, ["x"], "target", "classification")
    with pytest.raises(ValueError, match="fewer than 2") as error:
        materialize_cv(frame, X, y, "target", "classification", positions, 2, 42, None, None)
    assert "continuous target" not in str(error.value)


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("seed", [7, 41])
def test_default_cv_uses_requested_seed_and_fold_count(
    frame: pd.DataFrame, task: TargetType, seed: int
) -> None:
    """Compare materialized folds with the configured scikit-learn splitter."""
    X, y, positions = prepare_analysis_frame(frame, ["x"], "target", task)
    _, folds = materialize_cv(frame, X, y, "target", task, positions, 2, seed, None, None)
    splitter = StratifiedKFold if task == "classification" else KFold
    expected = splitter(n_splits=2, shuffle=True, random_state=seed).split(X, y)
    assert len(folds) == 2
    for (train, holdout), (expected_train, expected_holdout) in zip(folds, expected, strict=True):
        np.testing.assert_array_equal(train, expected_train)
        np.testing.assert_array_equal(holdout, expected_holdout)


def test_group_alignment_preserves_mixed_type_labels(frame: pd.DataFrame) -> None:
    """An explicit splitter can distinguish a numeric group from its text rendering."""

    class TypedLabelSplitter:
        """Split the two distinct group labels without fitting a model."""

        def split(
            self, X: pd.DataFrame, y: pd.Series[Any], groups: NDArray[np.object_] | None = None, /
        ) -> Iterable[tuple[NDArray[np.intp], NDArray[np.intp]]]:
            """Verify the original label types reach the group-aware boundary."""
            assert groups is not None
            assert groups.tolist() == [1] * 6 + ["1"] * 6
            left, right = np.arange(6, dtype=np.intp), np.arange(6, 12, dtype=np.intp)
            return [(left, right), (right, left)]

    X, y, positions = prepare_analysis_frame(frame, ["x"], "target", "classification")
    _, folds = materialize_cv(
        frame,
        X,
        y,
        "target",
        "classification",
        positions,
        2,
        42,
        TypedLabelSplitter(),
        [1] * 6 + ["1"] * 6,
    )
    assert len(folds) == 2


def test_materialize_cv_rejects_disjoint_rows_with_shared_groups(frame: pd.DataFrame) -> None:
    """Reject an explicit splitter that shares entity identities across its partitions."""

    class LeakingSplitter:
        """Accept group labels but produce row partitions that split the same groups."""

        def split(
            self, X: pd.DataFrame, y: pd.Series[Any], groups: NDArray[np.object_] | None = None, /
        ) -> Iterable[tuple[NDArray[np.intp], NDArray[np.intp]]]:
            """Yield disjoint rows with both target classes and repeated group labels."""
            assert groups is not None
            left, right = np.arange(6, dtype=np.intp), np.arange(6, 12, dtype=np.intp)
            return [(left, right), (right, left)]

    X, y, positions = prepare_analysis_frame(frame, ["x"], "target", "classification")
    with pytest.raises(ValueError, match="Group leakage between train and test folds"):
        materialize_cv(
            frame,
            X,
            y,
            "target",
            "classification",
            positions,
            2,
            42,
            LeakingSplitter(),
            [0, 1, 2, 3, 4, 5] * 2,
        )


def test_multiclass_and_undefined_metrics() -> None:
    """Avoid binary-only scorers for multiclass and preserve undefined fold gaps."""
    metrics = scoring("classification", pd.Series([0, 1, 2]))
    assert set(metrics) == {"balanced_accuracy", "f1_macro"}
    row = summarize_scores(
        "example",
        {
            "test_f1_macro": np.array([np.nan, np.nan]),
            "train_f1_macro": np.array([0.5, 0.7]),
            "fit_time": np.array([0.1, 0.2]),
            "score_time": np.array([0.1, 0.2]),
        },
        {"f1_macro": "f1_macro"},
    )
    assert row["Failed Folds"] == 2
    assert np.isnan(row["Mean F1 Macro"])
    assert np.isnan(row["Train-CV Gap F1 Macro"])


def test_rare_nominal_labels_do_not_suggest_regression() -> None:
    """Distinguish scarce nominal class support from a continuous target."""
    frame = pd.DataFrame({"x": range(6), "target": ["a", "a", "a", "a", "a", "b"]})
    X, y, positions = prepare_analysis_frame(frame, ["x"], "target", "classification")
    with pytest.raises(ValueError, match="fewer than 2") as error:
        materialize_cv(frame, X, y, "target", "classification", positions, 2, 42, None, None)
    assert "continuous target" not in str(error.value)


def test_materialize_cv_rejects_insufficient_regression_folds(frame: pd.DataFrame) -> None:
    """Reject an infeasible split count at the lower-level public CV boundary."""
    X, y, positions = prepare_analysis_frame(frame, ["x"], "target", "regression")
    with pytest.raises(ValueError, match=r"^cv_splits must be >= 2\.$"):
        materialize_cv(frame, X, y, "target", "regression", positions, 1, 42, None, None)


@pytest.mark.parametrize(("valid_rows", "fold_count"), [(4, 2), (5, 2), (6, 3), (11, 5)])
def test_default_regression_folds_respect_minimum_r2_support(
    valid_rows: int, fold_count: int
) -> None:
    """Use the largest feasible requested fold count after invalid targets are removed."""
    frame = pd.DataFrame(
        {"x": range(valid_rows + 2), "target": [np.nan, np.inf, *range(valid_rows)]}
    )
    X, y, positions = prepare_analysis_frame(frame, ["x"], "target", "regression")
    splitter, folds = materialize_cv(
        frame, X, y, "target", "regression", positions, 5, 42, None, None
    )
    assert isinstance(splitter, KFold)
    assert len(folds) == fold_count
    assert all(len(train) >= 2 and len(test) >= 2 for train, test in folds)
    np.testing.assert_array_equal(
        np.sort(np.concatenate([test for _, test in folds])), range(valid_rows)
    )


@pytest.mark.parametrize("valid_rows", [2, 3])
def test_regression_requires_four_valid_rows_for_two_partitions(valid_rows: int) -> None:
    """Reject an impossible automatic split using the eligible target count."""
    frame = pd.DataFrame({"x": range(valid_rows + 1), "target": [np.nan, *range(valid_rows)]})
    with pytest.raises(
        ValueError, match=rf"At least 4 rows with a valid target.*received {valid_rows}"
    ):
        benchmark_candidates(frame, ["x"], "target", "regression", tree_estimators=10)
    positions = np.arange(1, valid_rows + 1, dtype=np.intp)
    eligible = frame.iloc[positions]
    with pytest.raises(
        ValueError, match=f"^{escape('Regression CV requires at least four valid target rows.')}$"
    ):
        materialize_cv(
            frame,
            eligible[["x"]],
            column_series(eligible, "target"),
            "target",
            "regression",
            positions,
            5,
            42,
            None,
            None,
        )


def test_regression_reports_reduction_to_feasible_folds() -> None:
    """Reduce folds after coercing numeric strings and excluding unusable targets."""
    frame = pd.DataFrame(
        {
            "x": range(8),
            "target": ["not measured", "1.0", "2.0", "4.0", "8.0", "16.0", "32.0", "inf"],
        }
    )
    result = benchmark_candidates(frame, ["x"], "target", "regression", tree_estimators=10)
    assert result.summary["n_rows"] == 6
    assert result.summary["requested_cv_splits"] == 5
    assert result.summary["cv_splits"] == 3
    assert result.summary["experiment_design"]["fold_sizes"] == [[4, 2], [4, 2], [4, 2]]
    assert result.summary["findings"] == [
        {
            "code": "reduced_folds",
            "scope": "validation",
            "severity": "info",
            "support": 3,
            "reason": "Feasible fold count differs from request",
        }
    ]
    rmse = column_series(result.scores, "Mean RMSE")
    assert rmse.notna().all() and rmse.is_monotonic_increasing
    assert column_series(result.scores, "Failed Folds").eq(0).all()


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_benchmark_ranks_finite_scores_by_task_primary_metric(
    task: TargetType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify ranking, preprocessing roles and published design on fixed CV evidence."""
    regression = task == "regression"
    suffix = "Regressor" if regression else "Classifier"
    names = [
        f"Dummy{suffix}",
        "Ridge" if regression else "LogisticRegression",
        f"RandomForest{suffix}",
        f"ExtraTrees{suffix}",
        f"HistGradientBoosting{suffix}",
    ]
    raw_primary = (
        [np.nan, -0.55, -0.80, -0.90, -0.65] if regression else [np.nan, 0.55, 0.80, 0.90, 0.65]
    )
    secondary = [0.99, 0.90, 0.82, 0.70, 0.75]
    frame = pd.DataFrame(
        {
            "signal": [999, np.inf, -np.inf, *range(3, 13)],
            "coded": [3, 7] * 6 + [3],
            "target": [np.nan, *(range(12) if regression else [0, 1] * 6)],
        }
    )
    source = frame.copy(deep=True)
    first, second = np.arange(6, dtype=np.intp), np.arange(6, 12, dtype=np.intp)

    def evaluated(
        estimator: Pipeline, X: pd.DataFrame, y: pd.Series[Any], **options: object
    ) -> dict[str, NDArray[np.float64]]:
        """Return controlled fold scores and check the composition passed into sklearn."""
        assert isinstance(estimator, Pipeline)
        steps = cast(list[tuple[str, object]], estimator.get_params(deep=False)["steps"])
        assert [label for label, _ in steps] == ["preprocessor", "model"]
        name = type(steps[-1][1]).__name__
        index = names.index(name)
        assert list(X) == ["signal", "coded"]
        assert column_series(X, "signal").isna().tolist() == [True, True] + [False] * 10
        assert column_series(X, "coded").nunique() == 2
        assert column_series(X, "coded").dtype == object
        assert len(y) == len(X) == 12
        assert options["n_jobs"] is None
        requested = cast(dict[str, object], options["scoring"])
        expected = scoring(task, y)
        assert requested.keys() == expected.keys()
        for name_key, scorer in expected.items():
            assert (
                callable(requested[name_key]) if callable(scorer) else requested[name_key] == scorer
            )
        timing = np.array([0.125, 0.375], dtype=np.float64)
        primary = "neg_rmse" if regression else "balanced_accuracy"
        return {"fit_time": timing, "score_time": timing} | {
            f"{partition}_{metric}": np.full(
                2, raw_primary[index] if metric == primary else secondary[index], dtype=np.float64
            )
            for metric in scoring(task, y)
            for partition in ("train", "test")
        }

    monkeypatch.setattr("eda_studio.modeling.benchmarking.cross_validate", evaluated)
    result = benchmark_candidates(
        frame,
        ["signal", "coded"],
        "target",
        task,
        categorical_features=["coded"],
        cv=FixedSplitter([(first, second), (second, first)]),
        cv_splits=4,
        random_state=17,
        min_frequency=2,
        max_categories=31,
        tree_estimators=13,
    )
    pd.testing.assert_frame_equal(frame, source)
    ordered = [1, 4, 2, 3, 0] if regression else [3, 2, 4, 1, 0]
    metric = "Mean RMSE" if regression else "Mean Balanced Accuracy"
    assert column_series(result.scores, "Model").tolist() == [names[i] for i in ordered]
    assert result.summary["primary_metric"] == metric
    np.testing.assert_allclose(
        column_series(result.scores, metric).to_numpy(dtype=float),
        [abs(raw_primary[i]) for i in ordered],
    )
    assert column_series(result.scores, "Failed Folds").tolist() == [0, 0, 0, 0, 2]
    assert column_series(result.scores, "Mean Fit Time (s)").tolist() == [0.25] * 5
    summary = result.summary
    assert {
        key: summary[key]
        for key in (
            "target",
            "target_type",
            "n_rows",
            "n_features",
            "n_numeric_features",
            "n_categorical_features",
            "cv",
            "cv_splits",
            "requested_cv_splits",
            "identical_splits_for_all_models",
        )
    } == {
        "target": "target",
        "target_type": task,
        "n_rows": 12,
        "n_features": 2,
        "n_numeric_features": 1,
        "n_categorical_features": 1,
        "cv": "FixedSplitter",
        "cv_splits": 2,
        "requested_cv_splits": 4,
        "identical_splits_for_all_models": True,
    }
    design = summary["experiment_design"]
    assert design["fold_sizes"] == [[6, 6], [6, 6]]
    assert design["splitter"] == f"{FixedSplitter.__module__}.{FixedSplitter.__qualname__}"
    assert (design["requested_cv_splits"], design["random_state"], design["tree_estimators"]) == (
        4,
        17,
        13,
    )
    assert (design["min_frequency"], design["max_categories"]) == (2, 31)
    assert set(design["pipelines"]) == set(names)
    dependencies = ("eda-studio", "numpy", "pandas", "scikit-learn", "scipy", "joblib")
    assert {name: design["software"][name] for name in dependencies} == {
        name: version(name) for name in dependencies
    }
    for model in names:
        steps = design["pipelines"][model]["parameters"]["steps"]
        if model.startswith(("RandomForest", "ExtraTrees", "HistGradientBoosting")):
            assert steps[1][1]["parameters"]["random_state"] == 17
        preprocessor = steps[0][1]["parameters"]
        transformers = {
            name: (transformer, cols) for name, transformer, cols in preprocessor["transformers"]
        }
        assert transformers["numeric"][1] == ["signal"]
        assert transformers["categorical"][1] == ["coded"]
        cat_steps = transformers["categorical"][0]["parameters"]["steps"]
        assert cat_steps[-1][1]["class"].endswith(
            ".OrdinalEncoder" if model.startswith("HistGradientBoosting") else ".OneHotEncoder"
        )
        if not model.startswith("HistGradientBoosting"):
            options = cat_steps[-1][1]["parameters"]
            assert (options["min_frequency"], options["max_categories"]) == (2, 31)
    assert set(design["software"]["source_sha256"]) >= {
        "modeling/validation.py",
        "modeling/metrics.py",
    }


class CategoricalImputer(Protocol):
    """The array-returning categorical interface of the pinned imputer."""

    def fit_transform(self, values: pd.DataFrame) -> NDArray[np.object_]:
        """Fit and impute the supplied training-fold frame."""
        ...


def test_benchmark_passes_the_same_validated_folds_to_every_estimator(
    frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Require real estimator evaluation to reuse the caller's validated disjoint folds."""
    from eda_studio.modeling import benchmarking

    class MissingLabel(float):
        """A missing scalar with no defined representation as a category."""

        def __format__(self, format_spec: str) -> str:
            """Fail if the benchmark tries to generate a label for an absent value."""
            raise ValueError("Missing observations cannot be encoded as labels.")

    source_labels = [1, "1", "__MISSING__", MissingLabel(nan), "builtins.int:1", "segment"] * 2
    frame = frame.assign(category=pd.Series(source_labels, index=frame.index, dtype=object))
    folds = [
        (np.arange(0, 6, dtype=np.intp), np.arange(6, 12, dtype=np.intp)),
        (np.arange(6, 12, dtype=np.intp), np.arange(0, 6, dtype=np.intp)),
    ]
    captured: list[object] = []

    def evaluate(
        estimator: object, X: pd.DataFrame, y: pd.Series[Any], **kwargs: object
    ) -> dict[str, NDArray[np.float64]]:
        """Check sklearn receives the ordered folds, without actually fitting in this test."""
        assert list(X) == ["x", "category"]
        labels = column_series(X, "category")
        assert labels.nunique() == 5
        assert labels.isna().sum() == 2
        assert labels.iloc[2] != "__MISSING__"
        # The estimator's imputer must recognize the missing values on its actual fold input.
        first_fold = column_series(X.iloc[folds[0][0]], "category").to_frame()
        imputer = cast(
            CategoricalImputer, SimpleImputer(strategy="constant", fill_value="__MISSING__")
        )
        imputed = imputer.fit_transform(first_fold)
        assert imputed[3, 0] == "__MISSING__"
        assert imputed[2, 0] != "__MISSING__"
        assert len(y) == 12
        expected = kwargs["cv"]
        assert isinstance(expected, list) and len(cast(list[object], expected)) == len(folds)
        splits = cast(list[tuple[NDArray[np.intp], NDArray[np.intp]]], expected)
        for (train, held_out), (expected_train, expected_held_out) in zip(
            splits, folds, strict=True
        ):
            np.testing.assert_array_equal(train, expected_train)
            np.testing.assert_array_equal(held_out, expected_held_out)
        assert kwargs["return_train_score"] is True
        assert kwargs["error_score"] == "raise"
        captured.append(splits)
        metrics = scoring("classification", y)
        scores = np.array([0.5, 0.5], dtype=np.float64)
        return {"fit_time": scores, "score_time": scores} | {
            f"{scope}_{metric}": scores for metric in metrics for scope in ("train", "test")
        }

    monkeypatch.setattr(benchmarking, "cross_validate", evaluate)
    report = benchmark_candidates(
        frame,
        ["x", "category"],
        "target",
        "classification",
        cv=FixedSplitter(folds),
        tree_estimators=10,
    )
    assert column_series(frame, "category").tolist() == source_labels
    assert len(captured) == len(report.scores) >= 2
    assert all(split is captured[0] for split in captured)
    assert report.summary["cv_splits"] == 2
    expected_positions = b"".join(
        pack(f"<Q{len(partition)}q", len(partition), *partition.tolist())
        for fold in folds
        for partition in fold
    )
    assert (
        report.summary["experiment_design"]["folds_sha256"]
        == sha256(expected_positions).hexdigest()
    )


def test_classification_respects_the_configured_feasible_fold_count(frame: pd.DataFrame) -> None:
    """Require two held-out folds when the default splitter could otherwise create five."""
    X, y, positions = prepare_analysis_frame(frame, ["x"], "target", "classification")
    _, folds = materialize_cv(frame, X, y, "target", "classification", positions, 2, 42, None, None)
    assert len(folds) == 2
    np.testing.assert_array_equal(np.sort(np.concatenate([test for _, test in folds])), positions)


def test_constant_fold_targets_have_undefined_r2_and_defined_losses() -> None:
    """Exclude the library fallback from R² while retaining both held-out RMSE values."""
    frame = pd.DataFrame({"x": [0, 1, 2, 3], "target": [-1.0, 1.0, 5.0, 5.0]})
    varying = np.array([0, 1], dtype=np.intp)
    constant = np.array([2, 3], dtype=np.intp)
    report = benchmark_candidates(
        frame,
        ["x"],
        "target",
        "regression",
        cv=FixedSplitter([(varying, constant), (constant, varying)]),
        cv_splits=2,
        tree_estimators=10,
    )
    dummy = require_series(report.scores.set_index("Model").loc["DummyRegressor"])
    assert dummy["Mean R2"] == -25.0
    assert dummy["Mean Train R2"] == 0.0
    assert pd.isna(dummy["Std R2"])
    assert isclose(float(dummy["Mean RMSE"]), (5 + sqrt(26)) / 2)
    assert dummy["Failed Folds"] == 0
    assert "index" not in report.scores.columns
    assert report.scores.index.tolist() == list(range(len(report.scores)))
    assert report.summary["experiment_design"]["max_categories"] == 100
    assert report.summary["selection_warning"].startswith("Baseline comparison only.")
    assert "unbiased final performance estimate" in report.summary["selection_warning"]
    assert not any(row["code"] == "reduced_folds" for row in report.summary["findings"])
    assert {
        row["scope"]: (row["folds"], row["support"], row["severity"], row["reason"])
        for row in report.summary["findings"]
        if row["code"] == "constant_r2_target"
    } == {
        partition: (
            [fold],
            1,
            "info",
            "R² is undefined for a constant target within the fold partition",
        )
        for partition, fold in (("train_r2", 2), ("test_r2", 1))
    }
    assert {
        (row["metric"], row["support"])
        for row in report.summary["findings"]
        if row["code"] == "insufficient_defined_folds" and row["scope"] == "DummyRegressor"
    } == {("Std R2", 1), ("Std Train R2", 1)}


def test_regression_preparation_retains_positions_and_only_valid_targets() -> None:
    """Coerce target values, remove nonfinite targets and keep valid predictor rows."""
    index = pd.Index(["r6", "r3", "r1", "r9", "r8", "r4", "r2", "r5"])
    data = pd.DataFrame(
        {
            "amount": [np.inf, 7.0, -np.inf, 8.0, 4.0, 12.0, 5.5, 6.0],
            "group": ["n", "n", "s", "s", "n", "s", "n", "s"],
            "target": ["1", "unknown", "2.5", "-inf", "inf", None, "0", "-5"],
        },
        index=index,
    )
    original = data.copy(deep=True)

    X, y, positions = prepare_analysis_frame(data, ["group", "amount"], "target", "regression")

    np.testing.assert_array_equal(positions, [0, 2, 6, 7])
    expected_index = pd.Index(["r6", "r1", "r2", "r5"])
    expected = pd.DataFrame(
        {"group": ["n", "s", "n", "s"], "amount": [np.nan, np.nan, 5.5, 6.0]},
        index=expected_index,
    )
    pd.testing.assert_frame_equal(X, expected)
    pd.testing.assert_series_equal(
        y, pd.Series([1.0, 2.5, 0.0, -5.0], index=expected_index, name="target")
    )
    pd.testing.assert_frame_equal(data, original)


def test_classification_preserves_original_class_labels_and_positions() -> None:
    """Filter missing class labels while retaining string classes in their original order."""
    data = pd.DataFrame({"x": [9, 2, 3, 4, 5], "target": ["01", None, "02", "02", "01"]})
    X, y, positions = prepare_analysis_frame(data, ["x"], "target", "classification")
    np.testing.assert_array_equal(positions, [0, 2, 3, 4])
    assert X.index.tolist() == [0, 2, 3, 4]
    assert y.index.equals(X.index)
    assert y.tolist() == ["01", "02", "02", "01"]
    assert pd.isna(data.loc[1, "target"])


def test_classification_checks_class_count_after_filtering() -> None:
    """Report insufficient classes when the only other observed target is missing."""
    data = pd.DataFrame({"x": [9, 2, 3, 4, 5], "target": ["01", None, "01", "01", "01"]})
    with pytest.raises(
        ValueError, match=r"^Classification requires at least two target classes\.$"
    ):
        prepare_analysis_frame(data, ["x"], "target", "classification")


@pytest.mark.parametrize(
    ("indices", "error"),
    [
        (np.array([[-1], [1]], dtype=np.intp), "Invalid fold indices"),
        (np.array([0.5, 1.5]), "Invalid fold indices"),
        (np.array([True, False]), "Invalid fold indices"),
        (np.array([-1, 1], dtype=np.intp), "Invalid or repeated fold indices"),
        (np.array([0, 4], dtype=np.intp), "Invalid or repeated fold indices"),
    ],
)
def test_fold_indices_validate_shape_dtype_and_individual_bounds(
    indices: NDArray[np.generic], error: str
) -> None:
    """Reject either invalid bound, noninteger selectors and multidimensional indices."""
    a = np.array([0, 1], dtype=np.intp)
    b = np.array([2, 3], dtype=np.intp)
    with pytest.raises(ValueError, match=rf"^{error}$"):
        validate_folds([(cast(NDArray[np.intp], indices), b), (b, a)], 4, None)
