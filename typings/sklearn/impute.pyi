"""Imputation constructor subset."""

from typing import Literal

from .base import BaseEstimator

class SimpleImputer(BaseEstimator):
    """Univariate missing-value imputer."""
    def __init__(
        self,
        *,
        strategy: Literal["mean", "median", "constant"] = "mean",
        fill_value: str | float | None = None,
        add_indicator: bool = False,
        keep_empty_features: bool = False,
    ) -> None: ...
