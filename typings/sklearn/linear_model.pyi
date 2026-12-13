"""Constructor subset for linear baselines."""

from typing import Literal

from .base import BaseEstimator

class LogisticRegression(BaseEstimator):
    """Logistic classification estimator."""
    def __init__(
        self, *, max_iter: int = 100, class_weight: Literal["balanced"] | None = None
    ) -> None: ...

class Ridge(BaseEstimator):
    """L2-regularized regression estimator."""
    def __init__(self, alpha: float = 1.0) -> None: ...
