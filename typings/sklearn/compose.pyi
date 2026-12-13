"""ColumnTransformer constructor subset for heterogeneous data."""

from collections.abc import Sequence
from typing import Literal

from .base import BaseEstimator

class ColumnTransformer(BaseEstimator):
    """Column-selective preprocessing composition."""
    def __init__(
        self,
        transformers: Sequence[tuple[str, BaseEstimator, list[str]]],
        *,
        remainder: Literal["drop"] = "drop",
        sparse_threshold: float = 0.3,
    ) -> None: ...
