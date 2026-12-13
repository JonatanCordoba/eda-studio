"""Analytical regression oracles for association invariants."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from eda_studio.contracts import TargetType
from eda_studio.diagnostics import associations
from eda_studio.diagnostics.associations import (
    correlation_ratio,
    cramers_v_bias_corrected,
    mutual_information_scores,
    safe_corr,
    theils_u,
)


def test_theils_u_constant_target_and_constant_predictor() -> None:
    """A constant target is undefined, but a constant predictor explains nothing."""
    varying = pd.Series(["a", "a", "b", "b"])
    constant = pd.Series(["fixed"] * 4)
    assert math.isnan(theils_u(varying, constant))
    assert theils_u(constant, varying) == 0.0
    assert math.isclose(theils_u(varying, varying), 1.0)


def test_theils_u_insufficient_paired_observations() -> None:
    """Disjoint missing values leave no observations for entropy estimation."""
    assert math.isnan(theils_u(pd.Series(["a", None]), pd.Series([None, "b"])))
    assert math.isnan(theils_u(pd.Series(["a"]), pd.Series(["b"])))
    assert math.isclose(theils_u(pd.Series(["a", "b"]), pd.Series(["x", "y"])), 1.0)


@pytest.mark.parametrize("scale", [1e-300, 1e300])
def test_regression_mutual_information_survives_extreme_target_units(scale: float) -> None:
    """Check real estimator evidence across equivalent positive changes of target units."""
    predictor = np.linspace(-1.0, 1.0, 32)
    frame = pd.DataFrame({"x": predictor})
    ordinary = mutual_information_scores(
        frame, pd.Series(predictor), ["x"], [], "regression", 3, 17
    )
    extreme = mutual_information_scores(
        frame, pd.Series(predictor * scale), ["x"], [], "regression", 3, 17
    )
    assert ordinary["x"] > 0.5
    assert math.isclose(extreme["x"], ordinary["x"], rel_tol=1e-12)


@pytest.mark.parametrize(
    ("task", "requested", "neighbors"),
    [
        ("classification", 99, 5),
        ("regression", 0, 1),
    ],
)
def test_mutual_information_preserves_support_and_estimator_inputs(
    task: TargetType, requested: int, neighbors: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify the task, discrete masks, bounded neighborhoods and missing-value preparation."""
    sentinel = "__MODEL_SELECTION_MISSING__"
    frame = pd.DataFrame(
        {
            "nominal": [1, "1", sentinel, sentinel + "_", "1", None],
            "signal": [np.inf, 2, 4, np.nan, -np.inf, 3],
            "steady": [7.0] * 6,
            "empty": [np.nan] * 6,
            "label": ["only", None, "only", None, "only", "only"],
        }
    )
    target = (
        pd.Series([1, "1"] * 3, dtype=object)
        if task == "classification"
        else pd.Series([0.5, 2.0, 4.5, 8.0, 12.5, 18.0])
    )
    calls: list[str] = []

    def check(
        kind: TargetType,
        matrix: NDArray[np.float64],
        y: NDArray[np.generic],
        options: dict[str, object],
    ) -> NDArray[np.float64]:
        """Compare the estimator's actual input with a hand-built six-row fixture."""
        calls.append(kind)
        np.testing.assert_array_equal(
            options["discrete_features"], [True, False, False, False, True]
        )
        assert (options["n_neighbors"], options["random_state"]) == (neighbors, 17)
        np.testing.assert_array_equal(
            matrix[:, 1:4],
            [
                [3, 7, 0],
                [2, 7, 0],
                [4, 7, 0],
                [3, 7, 0],
                [3, 7, 0],
                [3, 7, 0],
            ],
        )
        nominal = matrix[:, 0]
        assert np.unique(nominal).size == 5 and nominal[1] == nominal[4]
        assert np.unique(matrix[:, 4]).size == 2
        np.testing.assert_array_equal(
            y, [0, 1] * 3 if kind == "classification" else [0.5, 2.0, 4.5, 8.0, 12.5, 18.0]
        )
        return np.array([0.45, -0.1, 0.9, 0.8, 0.7], dtype=np.float64)

    def classify(
        matrix: NDArray[np.float64], y: NDArray[np.generic], **options: object
    ) -> NDArray[np.float64]:
        """Supply a controlled nominal-target estimate."""
        return check("classification", matrix, y, options)

    def regress(
        matrix: NDArray[np.float64], y: NDArray[np.generic], **options: object
    ) -> NDArray[np.float64]:
        """Supply a controlled numeric-target estimate."""
        return check("regression", matrix, y, options)

    monkeypatch.setattr("sklearn.feature_selection.mutual_info_classif", classify)
    monkeypatch.setattr("sklearn.feature_selection.mutual_info_regression", regress)
    evidence = mutual_information_scores(
        frame, target, ["signal", "steady", "empty"], ["nominal", "label"], task, requested, 17
    )
    assert calls == [task]
    assert list(evidence) == list(frame.columns)
    assert evidence["nominal"] == 0.45 and evidence["signal"] == 0.0
    assert all(math.isnan(evidence[key]) for key in ("steady", "empty", "label"))


def test_categorical_contingency_uses_only_retained_pairs() -> None:
    """Missing rows and unused levels do not contribute to nominal associations."""
    x = pd.Series(pd.Categorical(["a", "a", "b", "b", None, "c"], categories=["a", "b", "c"]))
    y = pd.Series(pd.Categorical(["x", "x", "y", "y", "z", None], categories=["x", "y", "z"]))
    assert math.isclose(cramers_v_bias_corrected(x, y), 1.0)
    assert math.isclose(theils_u(x, y), 1.0)


def test_correlation_ratio_ignores_unused_groups() -> None:
    """An unobserved categorical level cannot contribute to between-group variance."""
    groups = pd.Series(pd.Categorical(["a", "a", "b", "b"], categories=["a", "b", "unused"]))
    values = pd.Series([1.0, 2.0, 5.0, 6.0])
    assert math.isclose(correlation_ratio(groups, values), math.sqrt(16 / 17))
    assert correlation_ratio(pd.Series(["a"] * 4), values) == 0.0
    assert math.isnan(correlation_ratio(groups, pd.Series([np.nan, np.inf, 1.0, np.nan])))


@pytest.mark.parametrize("values", [[1.0, 4.0], [1.0, 4.0, -np.inf]])
def test_correlation_ratio_accepts_two_finite_pairs(values: list[float]) -> None:
    """Two exact observations in separate groups explain all observed variation."""
    groups = pd.Series(["first", "second", "excluded"][: len(values)])
    assert correlation_ratio(groups, pd.Series(values)) == 1.0


def test_correlation_ratio_stays_bounded_when_each_group_has_one_observation() -> None:
    """Fully informative groups explain one unit of variance even with floating-point rounding."""
    groups = pd.Series(range(300))
    values = pd.Series([1.1 * index for index in range(300)])
    eta = correlation_ratio(groups, values)
    assert math.isclose(eta, 1.0, rel_tol=1e-12)
    assert eta <= 1.0


def test_correlation_discloses_nonfinite_estimator_result(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep an unavailable coefficient distinct from a real zero correlation."""

    def undefined(*_args: object) -> SimpleNamespace:
        """Represent a library result that exposes a statistic without valid support."""
        return SimpleNamespace(statistic=float("inf"))

    monkeypatch.setattr("eda_studio.diagnostics.associations.pearsonr", undefined)
    first = pd.Series([0.0, 1.0, 4.0, 9.0])
    second = pd.Series([1.0, 2.0, 3.0, 4.0])
    assert math.isnan(safe_corr(first, second, "pearson"))


@pytest.mark.parametrize(
    "values",
    [
        [1e300 * i for i in (-3, -1, 1, 3)],
        [5e307 * i for i in (-3, -1, 1, 3)],
        [1e-300 * i for i in (-3, -1, 1, 3)],
        [1e12 + i / 8192 for i in (-3, -1, 1, 3)],
    ],
    ids=["large", "opposite-extremes", "small", "close"],
)
def test_correlation_ratio_is_stable_at_finite_scales(values: list[float]) -> None:
    """For [-3, -1, 1, 3], the group means explain 16 of 20 squared units."""
    groups = pd.Series(["left", "left", "right", "right"])
    assert math.isclose(correlation_ratio(groups, pd.Series(values)), math.sqrt(4 / 5))


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ([[8, 2], [2, 8]], math.sqrt(73 / 225)),
        ([[5, 1, 4], [1, 5, 4]], math.sqrt(23 / 135)),
        ([[4, 4], [4, 4]], 0.0),
    ],
)
def test_cramers_v_corrects_finite_sample_bias(counts: list[list[int]], expected: float) -> None:
    """Check hand-computed bias corrections for square and rectangular tables."""
    pairs = [
        (row, column)
        for row, levels in enumerate(counts)
        for column, count in enumerate(levels)
        for _ in range(count)
    ]
    x = pd.Series([left for left, _ in pairs])
    y = pd.Series([right for _, right in pairs])
    assert math.isclose(cramers_v_bias_corrected(x, y), expected)
    assert math.isclose(cramers_v_bias_corrected(y, x), expected)


def test_theils_u_normalizes_by_the_predicted_variables_entropy() -> None:
    """For the joint counts [[2, 0], [1, 1]], H(Y|X) is half a bit."""
    x = pd.Series(["a", "a", "b", "b"])
    y = pd.Series(["major", "major", "major", "minor"])
    entropy_x = math.log(2)
    entropy_y = math.log(4) - 0.75 * math.log(3)
    information = entropy_y - entropy_x / 2
    assert math.isclose(theils_u(x, y), information / entropy_y)
    assert math.isclose(theils_u(y, x), information / entropy_x)


def test_nominal_associations_preserve_expected_mass_of_empty_cells() -> None:
    """Check Cramér's V and Theil's U against the joint counts [[3, 1], [0, 4]]."""
    x = pd.Series(["a"] * 4 + ["b"] * 4)
    y = pd.Series(["x"] * 3 + ["y"] * 5)
    assert math.isclose(cramers_v_bias_corrected(x, y), math.sqrt(8 / 15))
    entropy = -(3 / 8 * math.log(3 / 8) + 5 / 8 * math.log(5 / 8))
    conditional = -(3 / 4 * math.log(3 / 4) + 1 / 4 * math.log(1 / 4)) / 2
    assert math.isclose(theils_u(x, y), 1 - conditional / entropy)


def test_nominal_associations_handle_high_cardinality_with_sparse_pairs() -> None:
    """Two copies of each diagonal observation give a perfect nominal association."""
    left = pd.Series(np.repeat(np.arange(8192), 2))
    right = pd.Series(-left.to_numpy())
    assert math.isclose(cramers_v_bias_corrected(left, right), 1.0, rel_tol=1e-14)
    assert math.isclose(theils_u(left, right), 1.0, rel_tol=1e-14)


def test_correlations_use_the_same_finite_pairs_in_both_methods() -> None:
    """Drop invalid pairs, align by row label and distinguish linear from rank fit."""
    x = pd.Series([0, 1, 2, "invalid", np.inf, 5], index=pd.Index(list("abcdef")))
    y = pd.Series([np.inf, 26, 4, 0, 15, 1], index=pd.Index(list("fecadb")))
    assert math.isclose(safe_corr(x, y, "pearson"), math.sqrt(12 / 13))
    assert math.isclose(safe_corr(x, y, "spearman"), 1.0)


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_correlations_accept_exactly_three_paired_observations(
    method: Literal["pearson", "spearman"],
) -> None:
    """The minimum support applies to paired nullable observations."""
    x = pd.Series([-1, 0, 1, pd.NA, 5], dtype="Int64")
    y = pd.Series([1, 0, 1, 5, pd.NA], dtype="Float64")
    # Equal responses at opposite predictor values cancel the covariance.
    assert math.isclose(safe_corr(x, y, method), 0.0, abs_tol=1e-14)
    assert math.isclose(safe_corr(x, 2 * x + 1, method), 1.0, rel_tol=1e-14)


@pytest.mark.parametrize("method", ["pearson", "spearman"])
@pytest.mark.parametrize(
    ("left", "right"),
    [
        ([1.0, 2.0, np.inf], [2.0, 4.0, 6.0]),
        ([1.0, 2.0, 3.0], [2.0, 4.0, -np.inf]),
        ([1.0, 1.0, 1.0], [2.0, 4.0, 6.0]),
        ([1.0, 2.0, 3.0], [2.0, 2.0, 2.0]),
    ],
    ids=["nonfinite-left", "nonfinite-right", "constant-left", "constant-right"],
)
def test_correlations_require_varying_inputs_and_three_finite_pairs(
    method: Literal["pearson", "spearman"], left: list[float], right: list[float]
) -> None:
    """Return an undefined result without a software warning for ineligible pairs."""
    assert math.isnan(safe_corr(pd.Series(left), pd.Series(right), method))


@pytest.mark.parametrize(
    "values",
    [
        [1e12 + i / 8192 for i in range(5)],
        [float(np.finfo(float).max) * fraction for fraction in (-1.0, -0.5, 0.0, 0.5, 1.0)],
        [i * float.fromhex("0x0.0000000000001p-1022") for i in range(5)],
    ],
    ids=["near-constant", "near-overflow", "subnormal"],
)
def test_pearson_is_stable_across_finite_scales(values: list[float]) -> None:
    """Calculate the same signed coefficient for exactly affine finite measurements."""
    target = pd.Series([4.0, 3.0, 2.0, 1.0, 0.0])
    x = pd.Series(values)
    assert math.isclose(safe_corr(x, target, "pearson"), -1.0, rel_tol=1e-14)


@pytest.mark.parametrize("reverse", [False, True])
def test_eta_uses_observed_group_sizes_and_pairwise_support(reverse: bool) -> None:
    """Weight unequal groups by paired counts, independent of category and row order."""
    frame = pd.DataFrame(
        {
            "group": ["z", "z", "z", "a", "a", None, "a"],
            "value": [0.0, 2.0, 4.0, 5.0, 9.0, 100.0, -np.inf],
        }
    )
    if reverse:
        frame = frame.iloc[::-1]
    # Group means are 2 and 7. Between-group SS is 30 and within-group SS is 16.
    assert math.isclose(correlation_ratio(frame["group"], frame["value"]), math.sqrt(30 / 46))


def test_mutual_information_at_four_rows_distinguishes_missing_from_variation() -> None:
    """Use one bit of exact nominal information at the minimum supported sample size."""
    frame = pd.DataFrame(
        {
            "perfect": ["b", "b", "a", "a"],
            "binary": [0.0, 0.0, 1.0, 1.0],
            "constant": [0.0, np.nan, 0.0, 0.0],
        }
    )
    scores = mutual_information_scores(
        frame,
        pd.Series(["late", "late", "early", "early"]),
        ["binary", "constant"],
        ["perfect"],
        "classification",
        1,
        42,
    )
    assert math.isclose(scores["perfect"], math.log(2))
    assert math.isfinite(scores["binary"]) and scores["binary"] >= 0
    assert math.isnan(scores["constant"])


@pytest.mark.parametrize("count", [1, 3])
def test_mutual_information_rejects_misaligned_estimator_results(
    monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    """Do not silently drop a predictor or an extra score if the estimator changes shape."""

    def wrong_width(*args: object, **kwargs: object) -> NDArray[np.float64]:
        """Return too few or too many estimates for the two supplied predictors."""
        return np.zeros(count, dtype=np.float64)

    monkeypatch.setattr("sklearn.feature_selection.mutual_info_regression", wrong_width)
    frame = pd.DataFrame({"a": range(6), "b": range(6)})
    with pytest.raises(ValueError, match="zip"):
        mutual_information_scores(frame, pd.Series(range(6)), ["a", "b"], [], "regression", 2, 42)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_pearson_retains_small_signed_covariance(sign: float) -> None:
    """Preserve the sole nonzero cross-product beside much larger observations."""
    delta = sign * 2.0**-60
    x = pd.Series([0.0, 1.0, delta, -1.0, 0.0])
    y = pd.Series([0.0, 0.0, 1.0, 0.0, -1.0])
    # The centered cross-product is delta because y sums to zero.
    expected = delta / math.sqrt(2.0 * (2.0 + 0.8 * delta**2))
    assert math.isclose(safe_corr(x, y, "pearson"), expected, rel_tol=1e-12, abs_tol=0.0)


def test_theils_u_respects_lower_bound_near_independence() -> None:
    """Keep roundoff in an almost independent two-by-two table within the metric bounds."""
    counts = [4721, 4722, 4720, 4721]
    left = pd.Series(np.repeat([0, 0, 1, 1], counts))
    right = pd.Series(np.repeat([0, 1, 0, 1], counts))
    assert 0.0 <= theils_u(left, right) <= 1.0


def test_mi_preserves_numeric_storage_with_signed_infinities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep numerical storage through infinity masking and verify real median-imputed MI."""
    frame = pd.DataFrame({"x": [np.inf, 2, 4, np.nan, -np.inf, 3, 5, 6]})
    target = pd.Series([0, 1] * 4)
    imputed = pd.DataFrame({"x": [4.0, 2, 4, 4, 4, 3, 5, 6]})
    expected = mutual_information_scores(imputed, target, ["x"], [], "classification", 2, 17)
    scale = associations.scale_extreme_series
    observed: list[pd.Series[Any]] = []

    def observe(values: pd.Series[Any]) -> tuple[pd.Series[Any], int]:
        """Observe the predictor at the numeric buffer boundary without replacing scaling."""
        observed.append(values)
        return scale(values)

    monkeypatch.setattr(associations, "scale_extreme_series", observe)
    scores = mutual_information_scores(frame, target, ["x"], [], "classification", 2, 17)
    predictor = observed[0]
    assert pd.api.types.is_numeric_dtype(predictor.dtype)
    assert predictor.isna().tolist() == [True, False, False, True, True, False, False, False]
    assert scores == expected
