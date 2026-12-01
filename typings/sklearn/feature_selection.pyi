"""Dense-input univariate mutual-information API subset."""

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

def mutual_info_classif(
    X: NDArray[np.float64],
    y: ArrayLike,
    *,
    discrete_features: ArrayLike | Literal["auto"] = "auto",
    n_neighbors: int = 3,
    copy: bool = True,
    random_state: int | None = None,
    n_jobs: int | None = None,
) -> NDArray[np.float64]: ...
def mutual_info_regression(
    X: NDArray[np.float64],
    y: ArrayLike,
    *,
    discrete_features: ArrayLike | Literal["auto"] = "auto",
    n_neighbors: int = 3,
    copy: bool = True,
    random_state: int | None = None,
    n_jobs: int | None = None,
) -> NDArray[np.float64]: ...
