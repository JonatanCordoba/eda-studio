"""Binary scoring subset of the pinned scikit-learn API."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .base import BaseEstimator

type Scorer = Callable[[BaseEstimator, pd.DataFrame, pd.Series[Any]], float]

def average_precision_score(
    y_true: pd.Series[Any], y_score: NDArray[np.float64], *, pos_label: object = ...
) -> float:
    """Return non-interpolated average precision for the selected label."""
    ...

def roc_auc_score(y_true: NDArray[np.bool_], y_score: NDArray[np.float64]) -> float:
    """Return ranking AUC for a binary indicator."""
    ...

def make_scorer(
    score_func: Callable[..., float],
    *,
    response_method: tuple[str, str],
    **kwargs: object,
) -> Scorer:
    """Orient classifier responses using the requested positive label."""
    ...
