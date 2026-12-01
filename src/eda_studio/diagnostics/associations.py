"""Diagnostics associations for EDA Studio."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable
from typing import Any, Literal, Protocol, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import chi2_contingency, pearsonr, spearmanr

from eda_studio.contracts import TargetType
from eda_studio.data.schema import column_names, column_series, numeric_series


class _CorrelationResult(Protocol):
    """Scalar statistic of SciPy's result for two one-dimensional vectors."""

    @property
    @abstractmethod
    def statistic(self) -> float:
        """Return the signed real-valued correlation coefficient."""


_ScalarCorrelation = Callable[[NDArray[np.float64], NDArray[np.float64]], _CorrelationResult]


def cramers_v_bias_corrected(x: pd.Series[Any], y: pd.Series[Any]) -> float:
    """Bias-corrected Cramér's V for two nominal variables.

    Uses the finite-sample correction described by Bergsma (2013). Returns NaN
    when there are fewer than two observed levels in either variable.
    """
    valid = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(valid) < 2:
        return float("nan")
    x_codes, _ = pd.factorize(column_series(valid, "x").astype(object), sort=False)
    y_codes, _ = pd.factorize(column_series(valid, "y").astype(object), sort=False)
    table = pd.crosstab(x_codes, y_codes)
    if min(table.shape) < 2:
        return float("nan")
    # Each retained pair contributes exactly one count; len(valid) >= 2.
    n = float(len(valid))
    chi2 = float(chi2_contingency(table.to_numpy(), correction=False).statistic)

    r, k = table.shape
    phi2 = chi2 / n
    phi2_corrected = max(0.0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    r_corrected = r - ((r - 1) ** 2) / (n - 1)
    k_corrected = k - ((k - 1) ** 2) / (n - 1)
    denominator = min(k_corrected - 1, r_corrected - 1)
    if denominator <= 0:
        return float("nan")
    return float(np.clip(np.sqrt(phi2_corrected / denominator), 0.0, 1.0))


def theils_u(x: pd.Series[Any], y: pd.Series[Any]) -> float:
    """Theil's U, the uncertainty in categorical ``y`` reduced by knowing ``x``.

    This is directional: ``theils_u(x, y)`` estimates U(Y | X), whereas
    ``theils_u(y, x)`` estimates U(X | Y). It is the mutual information divided
    by the entropy of the target-side variable. It can be optimistic for
    high-cardinality predictors on small samples, so treat it descriptively.
    """
    valid = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(valid) < 2:
        return float("nan")
    x_codes, _ = pd.factorize(column_series(valid, "x").astype(object), sort=False)
    y_codes, _ = pd.factorize(column_series(valid, "y").astype(object), sort=False)
    table = pd.crosstab(x_codes, y_codes).to_numpy(dtype=float)
    # The table counts every retained pair, so its total is positive.
    total = float(len(valid))
    joint = table / total
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    expected = px @ py
    mask = joint > 0
    mutual_information = float(np.sum(joint[mask] * np.log(joint[mask] / expected[mask])))
    p_y = py.ravel()
    entropy_y = float(-np.sum(p_y[p_y > 0] * np.log(p_y[p_y > 0])))
    # A constant target has zero entropy, including after categorical encoding.
    if entropy_y <= 0:
        return float("nan")
    return float(np.clip(mutual_information / entropy_y, 0.0, 1.0))


def correlation_ratio(categories: pd.Series[Any], values: pd.Series[Any]) -> float:
    """Return sqrt(between-group SS / total SS) over finite paired observations.

    Fewer than two observations or a constant numeric response make eta
    undefined. A single group with a varying response explains zero variance.
    """
    valid = pd.DataFrame({"category": categories, "value": values}).dropna()
    if len(valid) < 2:
        return float("nan")
    vals = np.asarray(
        numeric_series(column_series(valid, "value")).to_numpy(dtype=float),
        dtype=np.float64,
    )
    finite = np.isfinite(vals)
    valid = valid.take(np.flatnonzero(finite))
    vals = vals[finite]
    if len(vals) < 2:
        return float("nan")

    # Eta is affine invariant. Center and scale before squaring differences.
    vals = _normalize_for_centering(vals)
    grand_mean = float(np.mean(vals, axis=None, dtype=np.float64))
    total = float(np.sum((vals - grand_mean) ** 2, axis=None, dtype=np.float64))
    if total == 0.0:
        return float("nan")
    between = 0.0
    group_codes, _ = pd.factorize(column_series(valid, "category").astype(object), sort=False)
    grouped_values = pd.DataFrame({"group_code": group_codes, "value": vals})
    for _, group in grouped_values.groupby("group_code", sort=False):
        group_vals = np.asarray(
            column_series(group, "value").to_numpy(dtype=float), dtype=np.float64
        )
        # Integer factor codes produce only observed, nonempty groups.
        group_mean = float(np.mean(group_vals, axis=None, dtype=np.float64))
        between += len(group_vals) * (group_mean - grand_mean) ** 2
    return float(np.sqrt(np.clip(between / total, 0.0, 1.0)))


def _normalize_for_centering(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Translate and scale a nonempty finite sample without overflowing."""
    # Rescale by a power of two before subtracting an observed value. This
    # preserves close float64 differences and puts opposite extremes in range.
    _, exponent = np.frexp(np.max(np.abs(values)))
    scaled = np.ldexp(values, -exponent)
    return scaled - scaled[0]


def safe_corr(
    x: pd.Series[Any], y: pd.Series[Any], method: Literal["pearson", "spearman"]
) -> float:
    """Compute a signed Pearson or Spearman coefficient on finite paired rows."""
    valid = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(valid) < 3:
        return float("nan")
    x_values = np.asarray(
        numeric_series(column_series(valid, "x")).to_numpy(dtype=float),
        dtype=np.float64,
    )
    y_values = np.asarray(
        numeric_series(column_series(valid, "y")).to_numpy(dtype=float),
        dtype=np.float64,
    )
    finite = np.isfinite(x_values) & np.isfinite(y_values)
    x_values, y_values = x_values[finite], y_values[finite]
    if len(x_values) < 3 or np.unique(x_values).size < 2 or np.unique(y_values).size < 2:
        return float("nan")
    if method == "pearson":
        x_values = _normalize_for_centering(x_values)
        y_values = _normalize_for_centering(y_values)
    # SciPy's general result type also supports multidimensional arrays.
    # These two one-dimensional float64 vectors produce one real statistic.
    correlate = cast(_ScalarCorrelation, pearsonr if method == "pearson" else spearmanr)
    result = float(correlate(x_values, y_values).statistic)
    return result if np.isfinite(result) else float("nan")


def _categorical_codes(series: pd.Series[Any]) -> NDArray[np.float64]:
    """Encode nominal values as codes without implying an ordinal distance."""
    values = series.astype(object).copy()
    sentinel = "__MODEL_SELECTION_MISSING__"
    while values.eq(sentinel).any():
        sentinel += "_"
    values = values.where(values.notna(), sentinel)
    codes, _ = pd.factorize(values, sort=False)
    return codes.astype(float)


def mutual_information_scores(
    X: pd.DataFrame,
    y: pd.Series[Any],
    numeric_cols: list[str],
    categorical_cols: list[str],
    target_type: TargetType,
    n_neighbors: int,
    random_state: int,
) -> dict[str, float]:
    """Estimate univariate MI; categorical codes are explicitly marked discrete."""
    from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

    features = column_names(X)
    n_rows = len(X)
    if n_rows < 4:
        return {col: float("nan") for col in features}

    matrix = np.zeros((n_rows, len(features)), dtype=float)
    discrete_mask = np.zeros(len(features), dtype=bool)
    unavailable: set[str] = set()

    for idx, col in enumerate(features):
        if col in numeric_cols:
            values = numeric_series(column_series(X, col)).replace([np.inf, -np.inf], np.nan)
            median = float(values.dropna().median()) if values.notna().any() else float("nan")
            if np.isnan(median):
                unavailable.add(col)
                matrix[:, idx] = 0.0
            else:
                matrix[:, idx] = values.fillna(median).to_numpy(dtype=float)
                if values.nunique(dropna=True) < 2:
                    unavailable.add(col)
        else:
            matrix[:, idx] = _categorical_codes(column_series(X, col))
            discrete_mask[idx] = True
            if column_series(X, col).nunique(dropna=True) < 2:
                unavailable.add(col)

    # KNN MI estimators need fewer neighbors than observations.
    neighbors = max(1, min(n_neighbors, n_rows - 1))
    if target_type == "classification":
        # Factorization preserves nominal labels without imposing an order.
        y_codes, _ = pd.factorize(y.astype(object), sort=False)
        scores = mutual_info_classif(
            matrix,
            y_codes,
            discrete_features=discrete_mask,
            n_neighbors=neighbors,
            random_state=random_state,
        )
    else:
        y_values = numeric_series(y).to_numpy(dtype=float)
        scores = mutual_info_regression(
            matrix,
            y_values,
            discrete_features=discrete_mask,
            n_neighbors=neighbors,
            random_state=random_state,
        )

    result = {col: float(max(0.0, score)) for col, score in zip(features, scores, strict=True)}
    for col in unavailable:
        result[col] = float("nan")
    return result
