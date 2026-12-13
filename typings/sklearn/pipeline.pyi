"""Pipeline constructor subset for fold-local composition."""

from collections.abc import Sequence

from .base import BaseEstimator

class Pipeline(BaseEstimator):
    """Sequential composition of preprocessing and an estimator."""
    def __init__(self, steps: Sequence[tuple[str, BaseEstimator]]) -> None: ...
