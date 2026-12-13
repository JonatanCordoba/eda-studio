"""Constructor subset for dummy baselines."""

from typing import Literal

from .base import BaseEstimator

class DummyClassifier(BaseEstimator):
    """Classification baseline."""
    def __init__(self, *, strategy: Literal["prior"] = "prior") -> None: ...

class DummyRegressor(BaseEstimator):
    """Regression baseline."""
    def __init__(self, *, strategy: Literal["mean"] = "mean") -> None: ...
