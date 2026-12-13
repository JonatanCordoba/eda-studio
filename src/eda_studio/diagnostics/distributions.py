"""Diagnostics distributions for EDA Studio."""

from __future__ import annotations

from collections.abc import Callable
from math import frexp, isfinite, ldexp
from typing import Any, TypedDict, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from eda_studio.data.schema import numeric_series

# Without weights and with density disabled, histogram returns integer counts
# and floating-point bin edges. Narrow only this documented overload.
_CountHistogram = Callable[
    [NDArray[np.float64], NDArray[np.float64]], tuple[NDArray[np.intp], NDArray[np.float64]]
]


class CategoryCount(TypedDict):
    """One categorical label and its observed count."""

    category: str
    count: int


def scale_extreme_series(values: pd.Series[Any]) -> tuple[pd.Series[Any], int]:
    """Scale extreme finite numeric samples before calculations that square deviations."""
    sample = np.asarray(values.to_numpy(dtype=float, na_value=np.nan), dtype=np.float64)
    largest = np.max(np.abs(sample), initial=0.0, where=np.isfinite(sample))
    _, exponent = frexp(float(largest))
    # This leaves room for both squaring and summing a large float64 sample.
    if abs(exponent) <= 450:
        # Fractional median imputation is invalid in nullable integer storage.
        return pd.Series(sample, index=values.index, name=values.name), 0
    return pd.Series(np.ldexp(sample, -exponent), index=values.index), exponent


def _unused_label(preferred: str, observed: set[str]) -> str:
    """Choose a reporting label that cannot also identify a real category."""
    if preferred not in observed:
        return preferred
    # The preferred label occupies one slot, so at least one numbered choice is free.
    return next(
        label
        for suffix in range(2, len(observed) + 2)
        if (label := f"{preferred} ({suffix})") not in observed
    )


def _category_counts(series: pd.Series[Any]) -> list[CategoryCount]:
    """Count category identities before choosing unique string display labels."""
    codes, observed = pd.factorize(series.astype(object), sort=False)
    original_labels = [str(value) for value in observed]
    reserved = set(original_labels)
    assigned: set[str] = set()
    labels: list[str] = []
    for label in original_labels:
        if label in assigned:
            label = _unused_label(label, reserved)
            reserved.add(label)
        assigned.add(label)
        labels.append(label)
    missing_label = _unused_label("(Missing)", reserved)
    counts = pd.Series(codes).value_counts()
    # The index consists only of integer factorization codes, including -1 for missing.
    return [
        {"category": missing_label if code == -1 else labels[cast(int, code)], "count": int(count)}
        for code, count in counts.items()
    ]


def distribution_for_column(
    series: pd.Series[Any],
    *,
    is_target: bool,
    task_type: str,
    force_categorical: bool = False,
    bins: int = 24,
    top_categories: int = 30,
) -> dict[str, Any]:
    """Summarize a numeric or categorical column with the existing report schema."""
    # A binary/integer class target is categorical for the target distribution.
    categorical = (
        force_categorical
        or (is_target and task_type == "classification")
        or pd.api.types.is_bool_dtype(series.dtype)
        or not pd.api.types.is_numeric_dtype(series.dtype)
    )
    if not categorical:
        sample = numeric_series(series).to_numpy(dtype=np.float64, na_value=np.nan)
        finite = sample[np.isfinite(sample)]
        return {
            "kind": "numeric",
            "count": int(finite.size),
            "missing": int(series.isna().sum()),
            "positive_infinity": int(np.count_nonzero(sample == np.inf)),
            "negative_infinity": int(np.count_nonzero(sample == -np.inf)),
            **_finite_distribution(finite, bins),
        }

    all_counts = _category_counts(series)
    plotted = all_counts[:top_categories]
    if len(all_counts) > top_categories:
        other = f"Other ({len(all_counts) - top_categories} levels)"
        plotted.append(
            {
                "category": _unused_label(other, {item["category"] for item in all_counts}),
                "count": int(sum(item["count"] for item in all_counts[top_categories:])),
            }
        )
    return {
        "kind": "categorical",
        "count": int(series.notna().sum()),
        "missing": int(series.isna().sum()),
        "categories": all_counts,
        "plot_categories": plotted,
        "unique": int(series.nunique(dropna=True)),
    }


def _finite_distribution(values: NDArray[np.float64], bins: int) -> dict[str, Any]:
    """Compute equal-width counts and sample moments on finite observations only."""
    if not values.size:
        return {"bins": [], "box": None, "undefined": {"box": "no_finite_observations"}}

    _, exponent = frexp(float(np.max(np.abs(values))))
    scaled = np.ldexp(values, -exponent)
    numeric_sample = pd.Series(scaled)
    # Extended intermediates keep interpolation and fences finite even for opposite extrema.
    quantiles = np.quantile(values.astype(np.longdouble), [0, 0.25, 0.5, 0.75, 1])
    minimum, q1, median, q3, maximum = quantiles
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    undefined: dict[str, str] = {}
    for statistic, required in (("std", 2), ("skewness", 3), ("kurtosis", 4)):
        if values.size < required:
            undefined[statistic] = "insufficient_support"
        elif statistic != "std" and minimum == maximum:
            undefined[statistic] = "zero_variance"
    box: dict[str, float | int | None] = {
        "min": float(minimum),
        "q1": float(q1),
        "median": float(median),
        "q3": float(q3),
        "max": float(maximum),
        "iqr": float(iqr),
        "lower_iqr_fence": float(lower),
        "upper_iqr_fence": float(upper),
        "iqr_outlier_count": int(np.count_nonzero((values < lower) | (values > upper))),
        "mean": ldexp(float(scaled.mean()), exponent),
        "std": float(np.ldexp(np.longdouble(scaled.std(ddof=1)), exponent))
        if "std" not in undefined
        else None,
        "skewness": float(cast(float, numeric_sample.skew()))
        if "skewness" not in undefined
        else None,
        "kurtosis": float(cast(float, numeric_sample.kurt()))
        if "kurtosis" not in undefined
        else None,
    }
    for key, result in box.items():
        if result is not None and not isfinite(result):
            box[key] = None
            undefined[key] = "outside_float_range"
    return {"bins": _histogram(values, bins), "box": box, "undefined": undefined}


def _histogram(values: NDArray[np.float64], bins: int) -> list[dict[str, float | int | str]]:
    """Use representable edges, collapsing zero-width intervals near float limits."""
    size = min(bins, max(1, int(np.sqrt(values.size))))
    lo, hi = np.longdouble(values.min()), np.longdouble(values.max())
    if lo == hi:
        lo, hi = lo - 0.5, hi + 0.5
    edges = np.unique(np.linspace(lo, hi, size + 1).astype(np.float64))
    if edges.size == 1:
        edges = np.repeat(edges, 2)
    counts, _ = cast(_CountHistogram, np.histogram)(values, edges)
    return [
        {
            "left": float(edges[i]),
            "right": float(edges[i + 1]),
            "count": int(count),
            "label": f"{edges[i]:.3g} \u2013 {edges[i + 1]:.3g}",
        }
        for i, count in enumerate(counts)
    ]
