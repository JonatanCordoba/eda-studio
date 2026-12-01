"""Diagnostics distributions for EDA Studio."""

from __future__ import annotations

from collections.abc import Callable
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
        numeric_sample = pd.Series(values)
        # A real float64 sample produces real-valued pandas moments.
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
                "mean": float(np.mean(values, axis=None, dtype=np.float64)),
                "std": float(np.std(values, axis=None, dtype=np.float64, ddof=1))
                if values.size > 1
                else 0.0,
                "skewness": float(cast(float, numeric_sample.skew())) if values.size > 2 else None,
                "kurtosis": float(cast(float, numeric_sample.kurt())) if values.size > 3 else None,
            },
        }

    missing = series.isna()
    labels = series.astype("object").map(str)
    if missing.any():
        labels = labels.mask(missing, _unused_label("(Missing)", set(labels[~missing])))
    value_counts = labels.value_counts(dropna=False)
    all_counts: list[CategoryCount] = [
        {"category": str(key), "count": int(value)} for key, value in value_counts.items()
    ]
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
