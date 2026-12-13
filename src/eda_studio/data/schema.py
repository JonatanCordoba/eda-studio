"""Data schema for EDA Studio."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pandas.util import hash_pandas_object

from eda_studio.contracts import TargetType

# Limit the dense analytical payload of sparse columns before allocating arrays.
MAX_SPARSE_BYTES = 64 * 1024 * 1024


def check_sparse_budget(rows: int, dtypes: Iterable[object]) -> None:
    """Bound sparse expansion across a frame, including implicit fill positions."""
    required = sum(
        max(8, np.dtype(dtype.type).itemsize)
        for dtype in dtypes
        if isinstance(dtype, pd.SparseDtype)
    )
    if rows * required > MAX_SPARSE_BYTES:
        raise ValueError("Sparse materialization exceeds the dense byte limit.")


def validate_inputs(
    df: pd.DataFrame,
    features: Sequence[str],
    target: str,
    target_type: TargetType,
    categorical_features: Sequence[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Validate input frame, task, target and feature selection."""
    if not isinstance(df, pd.DataFrame):  # pyright: ignore[reportUnnecessaryIsInstance]  # runtime API validation
        raise TypeError("df must be a pandas DataFrame.")
    if not df.columns.is_unique:
        raise ValueError("df must have unique column names.")
    if isinstance(features, str | bytes):
        raise TypeError("features must be a sequence of column names, not a single string.")
    if categorical_features is not None and isinstance(categorical_features, str | bytes):
        raise TypeError(
            "categorical_features must be a sequence of column names, not a single string."
        )
    if target_type not in ("classification", "regression"):
        raise ValueError("target_type must be 'classification' or 'regression'.")
    if not isinstance(target, str) or not target:  # pyright: ignore[reportUnnecessaryIsInstance]  # runtime API validation
        raise ValueError("target must be a non-empty column name.")
    if target not in df.columns:
        raise ValueError(f"Target column {target!r} is not present in df.")

    check_sparse_budget(len(df), df.dtypes)
    return _validate_feature_columns(df, features, target, categorical_features)


def _validate_feature_columns(
    df: pd.DataFrame,
    features: Sequence[str],
    target: str,
    categorical_features: Sequence[str] | None,
) -> tuple[list[str], list[str]]:
    """Validate predictor membership and categorical overrides."""
    feature_list = list(features)
    if not feature_list:
        raise ValueError("At least one feature must be supplied.")
    if len(feature_list) != len(set(feature_list)):
        raise ValueError("features contains duplicate column names.")
    if target in feature_list:
        raise ValueError("target must not also appear in features.")
    missing = [col for col in feature_list if col not in df.columns]
    if missing:
        raise ValueError(f"Feature columns not found in df: {missing}")

    forced_cats = list(categorical_features or [])
    unknown_cats = [col for col in forced_cats if col not in feature_list]
    if unknown_cats:
        raise ValueError(
            f"categorical_features must be a subset of features; invalid: {unknown_cats}"
        )
    return feature_list, forced_cats


def is_numeric_feature(series: pd.Series[Any]) -> bool:
    """Infer numeric predictors, treating booleans and datetimes as categorical."""
    return bool(pd.api.types.is_numeric_dtype(series.dtype)) and not bool(
        pd.api.types.is_bool_dtype(series.dtype)
    )


def prepare_analysis_frame(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    target_type: TargetType,
) -> tuple[pd.DataFrame, pd.Series[Any], NDArray[np.intp]]:
    """Return a non-mutating analytical view and original valid row positions."""
    work = require_frame(df.loc[:, [*features, target]]).copy()
    if target_type == "regression":
        y = numeric_series(column_series(work, target))
        y = y.replace([np.inf, -np.inf], np.nan)
        valid = y.notna()
        y = require_series(y.loc[valid]).astype(float)
    else:
        y = column_series(work, target)
        valid = y.notna()
        y = require_series(y.loc[valid])
        if y.nunique(dropna=True) < 2:
            raise ValueError("Classification requires at least two target classes.")

    valid_positions = np.flatnonzero(valid.to_numpy())
    X = require_frame(work.loc[valid, features]).copy()
    # Treat positive/negative infinity as missing rather than allowing metrics
    # or encoders to fail with opaque numerical errors.
    for col in features:
        if is_numeric_feature(column_series(X, col)):
            X[col] = numeric_series(column_series(X, col)).replace([np.inf, -np.inf], np.nan)
    if len(X) < 4:
        raise ValueError(
            f"At least 4 rows with a valid target are required for diagnostics; received {len(X)}."
        )
    return X, y, valid_positions


def dataframe_signature(df: pd.DataFrame) -> str:
    """Stable content signature used by existing compatible-history reports."""
    hasher = hashlib.sha256()
    hasher.update("\x1f".join(map(str, df.columns)).encode("utf-8"))
    hasher.update("\x1f".join(map(str, df.dtypes)).encode("utf-8"))
    row_hashes = hash_pandas_object(df, index=True, categorize=True)
    hasher.update(row_hashes.to_numpy(dtype="uint64").tobytes())
    return hasher.hexdigest()


def typed_dataframe_signature(df: pd.DataFrame, signature: str) -> str:
    """Bind a content signature to structured schema and object scalar types."""
    hasher = hashlib.sha256()
    hasher.update(b"eda-studio-dataframe-v2\x00")
    hasher.update(signature.encode("ascii"))
    hasher.update(json.dumps([list(map(str, df.columns)), list(map(str, df.dtypes))]).encode())
    # Pandas' object value hashes can coincide for text and numeric representations
    # of the same label. Bind the ordered scalar-type stream as well.
    for _, column in df.select_dtypes(include="object").items():
        types = column.map(lambda value: f"{type(value).__module__}.{type(value).__qualname__}")
        type_hashes = hash_pandas_object(types, index=False)
        hasher.update(type_hashes.to_numpy(dtype="<u8").tobytes())
    return hasher.hexdigest()


def column_names(frame: pd.DataFrame) -> list[str]:
    """Return validated string column labels from the tabular boundary."""
    names: list[str] = []
    for label in cast(Iterable[object], frame.columns):
        if not isinstance(label, str):
            raise ValueError("Column names must be strings.")
        names.append(label)
    return names


def column_series(frame: pd.DataFrame, name: str) -> pd.Series[Any]:
    """Select one column and reject ambiguous duplicate labels."""
    result = frame[name]
    try:
        return require_series(result)
    except TypeError as exc:
        raise ValueError(f"Column {name!r} does not identify a unique series.") from exc


def numeric_series(series: pd.Series[Any]) -> pd.Series[Any]:
    """Coerce numeric data while preserving the original Series index."""
    dtype = series.dtype
    if isinstance(dtype, pd.SparseDtype):
        check_sparse_budget(len(series), [dtype])
        # SparseArray cannot replace nonfinite entries in place. Retain implicit fills.
        series = pd.Series(series.to_numpy(), index=series.index, name=series.name)
    elif isinstance(dtype, pd.api.extensions.ExtensionDtype) and is_numeric_feature(series):
        if not isinstance(series.array, pd.arrays.IntegerArray | pd.arrays.FloatingArray):
            raise TypeError(f"Unsupported numerical extension dtype {dtype}")
    result = require_series(pd.to_numeric(series, errors="coerce"))
    if pd.api.types.is_complex_dtype(result.dtype):
        raise TypeError("Numeric analysis requires real values.")
    if result.dtype == np.longdouble:
        # Compare before narrowing so overflow cannot masquerade as source infinity.
        magnitude = np.abs(result.to_numpy())
        if np.any(np.isfinite(magnitude) & (magnitude > np.finfo(float).max)):
            raise ValueError(f"Finite {result.dtype} value exceeds the float64 range.")
    return result


def require_frame(value: object) -> pd.DataFrame:
    """Narrow a pandas indexing result to a DataFrame at runtime."""
    if not isinstance(value, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
    return value


def require_series(value: object) -> pd.Series[Any]:
    """Narrow a pandas indexing result to a Series at runtime."""
    if not isinstance(value, pd.Series):
        raise TypeError("Expected a pandas Series.")
    return cast("pd.Series[Any]", value)


def string_values(series: pd.Series[Any]) -> list[str]:
    """Read string-valued report labels without coercing unexpected values."""
    labels: list[str] = []
    for value in cast(Iterable[object], series):
        if not isinstance(value, str):
            raise TypeError("Expected a string-valued Series.")
        labels.append(value)
    return labels


def parse_task_type(value: str) -> TargetType:
    """Validate a task name at a CLI, HTTP or public API boundary."""
    if value == "classification":
        return "classification"
    if value == "regression":
        return "regression"
    raise ValueError("task_type must be 'classification' or 'regression'.")
