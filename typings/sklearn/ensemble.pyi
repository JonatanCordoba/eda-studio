"""Constructor subsets for the tree and histogram baselines."""

from collections.abc import Sequence
from typing import Literal

from .base import BaseEstimator

class RandomForestClassifier(BaseEstimator):
    """Random forest classifier."""
    def __init__(
        self,
        n_estimators: int = 100,
        *,
        min_samples_leaf: int = 1,
        class_weight: Literal["balanced"] | None = None,
        n_jobs: int | None = None,
        random_state: int | None = None,
    ) -> None: ...

class ExtraTreesClassifier(BaseEstimator):
    """Extremely randomized tree classifier."""
    def __init__(
        self,
        n_estimators: int = 100,
        *,
        min_samples_leaf: int = 1,
        class_weight: Literal["balanced"] | None = None,
        n_jobs: int | None = None,
        random_state: int | None = None,
    ) -> None: ...

class RandomForestRegressor(BaseEstimator):
    """Random forest regressor."""
    def __init__(
        self,
        n_estimators: int = 100,
        *,
        min_samples_leaf: int = 1,
        n_jobs: int | None = None,
        random_state: int | None = None,
    ) -> None: ...

class ExtraTreesRegressor(BaseEstimator):
    """Extremely randomized tree regressor."""
    def __init__(
        self,
        n_estimators: int = 100,
        *,
        min_samples_leaf: int = 1,
        n_jobs: int | None = None,
        random_state: int | None = None,
    ) -> None: ...

class HistGradientBoostingClassifier(BaseEstimator):
    """Histogram gradient boosting classifier."""
    def __init__(
        self,
        *,
        max_iter: int = 100,
        learning_rate: float = 0.1,
        max_leaf_nodes: int | None = 31,
        min_samples_leaf: int = 20,
        l2_regularization: float = 0.0,
        categorical_features: Sequence[bool] | Literal["from_dtype"] | None = "from_dtype",
        class_weight: Literal["balanced"] | None = None,
        random_state: int | None = None,
    ) -> None: ...

class HistGradientBoostingRegressor(BaseEstimator):
    """Histogram gradient boosting regressor."""
    def __init__(
        self,
        *,
        max_iter: int = 100,
        learning_rate: float = 0.1,
        max_leaf_nodes: int | None = 31,
        min_samples_leaf: int = 20,
        l2_regularization: float = 0.0,
        categorical_features: Sequence[bool] | Literal["from_dtype"] | None = "from_dtype",
        random_state: int | None = None,
    ) -> None: ...
