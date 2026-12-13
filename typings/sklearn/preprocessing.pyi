"""Encoder and scaler constructor subsets."""

from typing import Literal

from .base import BaseEstimator

class StandardScaler(BaseEstimator):
    """Numeric scaling transformer."""
    def __init__(self, *, with_mean: bool = True) -> None: ...

class OneHotEncoder(BaseEstimator):
    """One-hot categorical transformer."""
    def __init__(
        self,
        *,
        handle_unknown: Literal["error", "infrequent_if_exist"] = "error",
        min_frequency: int | float | None = None,
        max_categories: int | None = None,
        sparse_output: bool = True,
    ) -> None: ...

class OrdinalEncoder(BaseEstimator):
    """Integer-code categorical transformer."""
    def __init__(
        self,
        *,
        handle_unknown: Literal["error", "use_encoded_value"] = "error",
        unknown_value: int | float | None = None,
        max_categories: int | None = None,
    ) -> None: ...
