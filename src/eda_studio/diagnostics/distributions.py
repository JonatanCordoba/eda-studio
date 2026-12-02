"""Diagnostics distributions for EDA Studio."""

from __future__ import annotations

from collections.abc import Callable
from math import frexp, ldexp
from typing import Any, TypedDict, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from eda_studio.data.schema import numeric_series

# Without weights and with density disabled, histogram returns integer counts
# and floating-point bin edges. Narrow only this documented overload.
_CountHistogram = Callable[[NDArray[np.float64], int], tuple[NDArray[np.intp], NDArray[np.float64]]]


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
        return values, 0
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
        values = np.asarray(
            numeric_series(series)
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
            .to_numpy(dtype=float),
            dtype=np.float64,
        )
        if values.size == 0:
            return {
                "kind": "numeric",
                "count": 0,
                "missing": int(series.isna().sum()),
                "bins": [],
                "box": None,
                "undefined": {"box": "no_finite_observations"},
            }
        counts, edges = cast(_CountHistogram, np.histogram)(
            values, min(bins, max(1, int(np.sqrt(values.size))))
        )
        histogram = [
            {
                "left": float(edges[i]),
                "right": float(edges[i + 1]),
                "count": int(counts[i]),
                "label": f"{edges[i]:.3g} \u2013 {edges[i + 1]:.3g}",
            }
            for i in range(len(counts))
        ]
        quantiles = np.quantile(values, [0, 0.25, 0.5, 0.75, 1])
        q1, median, q3 = float(quantiles[1]), float(quantiles[2]), float(quantiles[3])
        iqr = q3 - q1
        lower_fence, upper_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        # Use an exact power-of-two scale before raising deviations to powers.
        # Only the mean and sample standard deviation carry the input units.
        _, exponent = frexp(float(np.max(np.abs(values))))
        scaled = np.ldexp(values, -exponent)
        numeric_sample = pd.Series(scaled)
        constant = bool(quantiles[0] == quantiles[4])
        undefined = {}
        for statistic, minimum in (("std", 2), ("skewness", 3), ("kurtosis", 4)):
            if values.size < minimum:
                undefined[statistic] = "insufficient_support"
            elif statistic != "std" and constant:
                undefined[statistic] = "zero_variance"
        return {
            "kind": "numeric",
            "count": int(values.size),
            "missing": int(series.isna().sum()),
            "bins": histogram,
            "box": {
                "min": float(quantiles[0]),
                "q1": q1,
                "median": median,
                "q3": q3,
                "max": float(quantiles[4]),
                "iqr": float(iqr),
                "lower_iqr_fence": float(lower_fence),
                "upper_iqr_fence": float(upper_fence),
                "iqr_outlier_count": int(np.sum((values < lower_fence) | (values > upper_fence))),
                "mean": ldexp(float(np.mean(scaled, axis=None, dtype=np.float64)), exponent),
                "std": ldexp(float(np.std(scaled, axis=None, dtype=np.float64, ddof=1)), exponent)
                if "std" not in undefined
                else None,
                "skewness": float(cast(float, numeric_sample.skew()))
                if "skewness" not in undefined
                else None,
                "kurtosis": float(cast(float, numeric_sample.kurt()))
                if "kurtosis" not in undefined
                else None,
            },
            "undefined": undefined,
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
