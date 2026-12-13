"""Regression oracles for the numeric library boundaries."""

import math

import numpy as np
import pandas as pd

from eda_studio.diagnostics.associations import correlation_ratio, safe_corr
from eda_studio.diagnostics.distributions import distribution_for_column


def test_correlation_ratio_preserves_paired_positions() -> None:
    """Exclude nonfinite observations without misaligning repeated index labels."""
    index = pd.Index([10, 10, 30, 30, 50, 60])
    categories = pd.Series(["a", "a", "b", "b", "a", "b"], index=index)
    values = pd.Series([1.0, 2.0, 5.0, 6.0, np.inf, np.nan], index=index)
    assert math.isclose(correlation_ratio(categories, values), math.sqrt(16 / 17))


def test_scalar_correlations_with_nonfinite_rows() -> None:
    """Both SciPy functions return the signed statistic for paired finite vectors."""
    x = pd.Series([1.0, 2.0, 3.0, 4.0, np.inf, np.nan])
    y = pd.Series([-2.0, -4.0, -6.0, -8.0, 1.0, 2.0])
    assert math.isclose(safe_corr(x, y, "pearson"), -1.0)
    assert math.isclose(safe_corr(x, y, "spearman"), -1.0)


def test_numeric_histogram_and_moments() -> None:
    """Preserve unweighted counts, quantiles and unbiased sample moments."""
    series = pd.Series([1.0, 2.0, 3.0, 4.0, np.inf, np.nan])
    result = distribution_for_column(series, is_target=False, task_type="regression")
    assert result["count"] == 4
    bins: list[dict[str, int | float | str]] = result["bins"]
    assert [entry["count"] for entry in bins] == [2, 2]
    assert result["bins"][0]["left"] == 1.0
    assert result["bins"][-1]["right"] == 4.0
    box: dict[str, float] = result["box"]
    assert box["median"] == 2.5
    assert box["mean"] == 2.5
    assert math.isclose(box["std"], math.sqrt(5 / 3))
    assert math.isclose(box["skewness"], 0.0, abs_tol=1e-12)
    assert math.isclose(box["kurtosis"], -1.2)
