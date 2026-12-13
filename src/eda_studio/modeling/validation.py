"""Modeling validation for EDA Studio."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Iterable, Sequence
from inspect import signature
from typing import Any, Protocol, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit

from eda_studio.contracts import TargetType
from eda_studio.data.schema import column_series, require_series


class GroupedCVSplitter(Protocol):
    """Structural interface for scikit-learn-compatible splitters."""

    @abstractmethod
    def split(
        self, X: pd.DataFrame, y: pd.Series[Any], groups: NDArray[np.object_] | None = None, /
    ) -> Iterable[tuple[NDArray[np.intp], NDArray[np.intp]]]:
        """Yield train and validation row indices."""


class UngroupedCVSplitter(Protocol):
    """Legacy custom splitter that accepts only X and y."""

    @abstractmethod
    def split(
        self, X: pd.DataFrame, y: pd.Series[Any], /
    ) -> Iterable[tuple[NDArray[np.intp], NDArray[np.intp]]]:
        """Yield train and validation indices without group support."""


CVSplitter = GroupedCVSplitter | UngroupedCVSplitter


def validate_folds(
    folds: Sequence[tuple[NDArray[np.intp], NDArray[np.intp]]],
    n_rows: int,
    groups: NDArray[np.generic] | None,
) -> None:
    """Reject invalid indices, overlap, and group leakage before fitting."""
    if len(folds) < 2:
        raise ValueError("The supplied CV splitter must generate at least 2 folds.")
    for train, test in folds:
        for indices in (train, test):
            if (
                indices.ndim != 1
                or not np.issubdtype(indices.dtype, np.integer)
                or not len(indices)
            ):
                raise ValueError("Invalid fold indices")
            if (
                np.any(indices < 0)
                or np.any(indices >= n_rows)
                or len(np.unique(indices)) != len(indices)
            ):
                raise ValueError("Invalid or repeated fold indices")
        if np.intersect1d(train, test).size:
            raise ValueError("Train and test indices overlap")
        if groups is not None and set(groups[train]).intersection(groups[test]):
            raise ValueError("Group leakage between train and test folds")


def materialize_cv(
    df: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series[Any],
    target: str,
    target_type: TargetType,
    valid_positions: NDArray[np.intp],
    cv_splits: int,
    random_state: int,
    cv: CVSplitter | None,
    groups: Sequence[object] | NDArray[np.generic] | None,
) -> tuple[CVSplitter, list[tuple[NDArray[np.intp], NDArray[np.intp]]]]:
    """Materialize one shared, validated set of folds for every candidate."""
    aligned_groups = _align_groups(df, X, valid_positions, groups)

    cv = _choose_splitter(
        df, X, y, target, target_type, cv_splits, random_state, cv, aligned_groups
    )

    # Materialize once: all candidate models receive precisely identical folds,
    # even when a caller supplies a randomized splitter without a fixed seed.
    cv_indices = _split_once(cv, X, y, aligned_groups)
    validate_folds(cv_indices, len(X), aligned_groups)

    for train, test in cv_indices:
        if target_type == "classification" and (
            y.take(train).nunique() != y.nunique() or y.take(test).nunique() != y.nunique()
        ):
            raise ValueError("Every classification fold needs support for every class.")
        if target_type == "regression" and (len(train) < 2 or len(test) < 2):
            raise ValueError("Regression R² requires at least two rows in each fold.")
        if isinstance(cv, TimeSeriesSplit) and max(train) >= min(test):
            raise ValueError("Temporal fold violates row ordering.")
    return cv, cv_indices


def _align_groups(
    df: pd.DataFrame,
    X: pd.DataFrame,
    valid_positions: NDArray[np.intp],
    groups: Sequence[object] | NDArray[np.generic] | None,
) -> NDArray[np.object_] | None:
    """Align group identities with the retained target rows."""
    aligned_groups = None
    if groups is not None:
        groups_array = np.asarray(groups, dtype=object)
        if len(groups_array) == len(df):
            aligned_groups = groups_array[valid_positions]
        elif len(groups_array) == len(X):
            aligned_groups = groups_array
        else:
            raise ValueError(
                "groups must have one value per original row or one value per row "
                "remaining after invalid targets are removed."
            )
        if pd.isna(aligned_groups).any():
            raise ValueError("groups contains missing values after target-row filtering.")
    return aligned_groups


def _choose_splitter(
    df: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series[Any],
    target: str,
    target_type: TargetType,
    cv_splits: int,
    random_state: int,
    cv: CVSplitter | None,
    aligned_groups: NDArray[np.object_] | None,
) -> CVSplitter:
    """Choose a feasible splitter or validate the caller-provided split contract."""
    if cv is None:
        if aligned_groups is not None:
            raise ValueError("Groups require an explicit group-aware splitter.")
        if target_type == "classification":
            class_counts = y.value_counts(dropna=True)
            min_class_count = int(class_counts.min())
            n_splits = min(cv_splits, min_class_count)
            if n_splits < 2:
                rare_classes = require_series(class_counts[class_counts < 2])
                rare_summary = ", ".join(
                    f"{str(label)!r}: {int(count)}" for label, count in rare_classes.head(5).items()
                )
                numeric_target = pd.api.types.is_numeric_dtype(column_series(df, target))
                unique_share = float(y.nunique(dropna=True) / len(y)) if len(y) else 0.0
                task_hint = ""
                if numeric_target and unique_share > 0.5:
                    task_hint = (
                        f" The target is numeric with {y.nunique(dropna=True)} unique values "
                        f"among {len(y)} valid rows ({unique_share:.1%}); it may be a continuous "
                        "target. Select Regression in the dashboard, or pass --task regression "
                        "to the CLI, if that matches the prediction problem."
                    )
                raise ValueError(
                    "Stratified classification CV cannot run because at least one target class "
                    f"has fewer than 2 valid observations (rarest classes: {rare_summary}). "
                    "Every class needs at least 2 observations. Choose the correct target, "
                    "merge rare labels only when they are semantically equivalent, or collect "
                    f"more observations.{task_hint}"
                )
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        else:
            if cv_splits < 2:
                raise ValueError("cv_splits must be >= 2.")
            # Every train and held-out partition needs at least two rows for R².
            n_splits = min(cv_splits, len(X) // 2)
            if n_splits < 2:
                raise ValueError("Regression CV requires at least four valid target rows.")
            cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    elif not callable(getattr(cv, "split", None)):
        raise TypeError("cv must be a scikit-learn-compatible splitter with a split method.")
    return cv


def _split_once(
    cv: CVSplitter, X: pd.DataFrame, y: pd.Series[Any], groups: NDArray[np.object_] | None
) -> list[tuple[NDArray[np.intp], NDArray[np.intp]]]:
    """Support legacy ungrouped splitters without retrying a failed execution."""
    try:
        signature(cv.split).bind(X, y, groups)
    except TypeError:
        if groups is not None:
            raise ValueError("The supplied splitter does not accept group identities.") from None
        # Signature binding, not an execution error, establishes the two-argument contract.
        legacy = cast(UngroupedCVSplitter, cv)
        return list(legacy.split(X, y))
    return list(cast(GroupedCVSplitter, cv).split(X, y, groups))
