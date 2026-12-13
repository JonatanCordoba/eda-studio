"""Split and cross-validation API subset used by the benchmark."""

from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .base import BaseEstimator
from .metrics import Scorer

type Fold = tuple[NDArray[np.intp], NDArray[np.intp]]

class KFold:
    """K-fold row splitter."""
    def __init__(
        self, n_splits: int = 5, *, shuffle: bool = False, random_state: int | None = None
    ) -> None: ...
    def split(
        self,
        X: pd.DataFrame,
        y: pd.Series[Any] | None = None,
        groups: NDArray[np.generic] | None = None,
    ) -> Iterator[Fold]: ...

class StratifiedKFold:
    """Class-stratified row splitter."""
    def __init__(
        self, n_splits: int = 5, *, shuffle: bool = False, random_state: int | None = None
    ) -> None: ...
    def split(
        self,
        X: pd.DataFrame,
        y: pd.Series[Any],
        groups: NDArray[np.generic] | None = None,
    ) -> Iterator[Fold]: ...

class GroupKFold:
    """Disjoint-group splitter."""
    def __init__(
        self, n_splits: int = 5, *, shuffle: bool = False, random_state: int | None = None
    ) -> None: ...
    def split(
        self,
        X: pd.DataFrame,
        y: pd.Series[Any] | None = None,
        groups: NDArray[np.generic] | None = None,
    ) -> Iterator[Fold]: ...

class TimeSeriesSplit:
    """Ordered temporal splitter."""
    def __init__(
        self,
        n_splits: int = 5,
        *,
        max_train_size: int | None = None,
        test_size: int | None = None,
        gap: int = 0,
    ) -> None: ...
    def split(
        self,
        X: pd.DataFrame,
        y: pd.Series[Any] | None = None,
        groups: NDArray[np.generic] | None = None,
    ) -> Iterator[Fold]: ...

def cross_validate(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series[Any],
    *,
    cv: Sequence[Fold],
    scoring: Mapping[str, str | Scorer],
    return_train_score: bool = False,
    n_jobs: int | None = None,
    error_score: float | Literal["raise"] = ...,
) -> dict[str, NDArray[np.float64]]: ...
