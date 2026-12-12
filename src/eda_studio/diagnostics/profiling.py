"""Diagnostics profiling for EDA Studio."""

from __future__ import annotations

import json
from collections.abc import Sequence
from math import isfinite, isinf, ldexp
from typing import Any, SupportsFloat, cast

import numpy as np
import pandas as pd

from eda_studio.contracts import DiagnosticReport
from eda_studio.data.schema import column_names, column_series, is_numeric_feature, numeric_series
from eda_studio.diagnostics.distributions import distribution_for_column, scale_extreme_series


def _sample_deviation(values: pd.Series[Any], exponent: int) -> float:
    """Restore sample units or leave an unrepresentable deviation undefined."""
    try:
        return ldexp(float(values.std()), exponent)
    except OverflowError:
        return np.nan


def column_profile(X: pd.DataFrame, features: list[str], numeric_cols: list[str]) -> pd.DataFrame:
    """Profile predictors on the analytical view."""
    profile_rows: list[dict[str, Any]] = []
    for col in features:
        series = column_series(X, col)
        profile: dict[str, Any] = {
            "Feature": col,
            "Type": "Numeric" if col in numeric_cols else "Categorical",
            "Missing Count": int(series.isna().sum()),
            "Missing Rate": float(series.isna().mean()),
            "Unique Values": int(series.nunique(dropna=True)),
            "Unique Ratio": float(series.nunique(dropna=True) / max(len(X), 1)),
        }
        if col in numeric_cols:
            numeric_values, exponent = scale_extreme_series(numeric_series(series).dropna())
            profile.update(
                {
                    "Mean": ldexp(float(numeric_values.mean()), exponent)
                    if not numeric_values.empty
                    else np.nan,
                    "Std": _sample_deviation(numeric_values, exponent)
                    if len(numeric_values) > 1
                    else np.nan,
                    "Min": ldexp(float(numeric_values.min()), exponent)
                    if not numeric_values.empty
                    else np.nan,
                    "P25": ldexp(float(numeric_values.quantile(0.25)), exponent)
                    if not numeric_values.empty
                    else np.nan,
                    "Median": ldexp(float(numeric_values.median()), exponent)
                    if not numeric_values.empty
                    else np.nan,
                    "P75": ldexp(float(numeric_values.quantile(0.75)), exponent)
                    if not numeric_values.empty
                    else np.nan,
                    "Max": ldexp(float(numeric_values.max()), exponent)
                    if not numeric_values.empty
                    else np.nan,
                    "Most Frequent": np.nan,
                    "Most Frequent Count": np.nan,
                }
            )
        else:
            counts = series.dropna().value_counts()
            profile.update(
                {
                    "Mean": np.nan,
                    "Std": np.nan,
                    "Min": np.nan,
                    "P25": np.nan,
                    "Median": np.nan,
                    "P75": np.nan,
                    "Max": np.nan,
                    "Most Frequent": str(counts.index[0]) if not counts.empty else np.nan,
                    "Most Frequent Count": int(counts.iloc[0]) if not counts.empty else 0,
                }
            )
        profile_rows.append(profile)

    column_report = (
        pd.DataFrame(profile_rows)
        .sort_values(["Missing Rate", "Unique Values"], ascending=[False, False])
        .reset_index(drop=True)
    )

    return column_report


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a frame to JSON-safe records while preserving finite float values."""
    if frame.empty:
        return []
    encoded = frame.to_json(orient="records", date_format="iso")
    records = cast(list[dict[str, Any]], json.loads(encoded))
    # Keep pandas' date and null handling while restoring floats rounded by to_json.
    for record, values in zip(records, frame.itertuples(index=False, name=None), strict=True):
        for column, value in zip(record, values, strict=True):
            if isinstance(value, float | np.floating):
                number = float(cast(SupportsFloat, value))
                if isfinite(number):
                    record[column] = number
    return records


def _describe_original(frame: pd.DataFrame, distributions: list[dict[str, Any]]) -> pd.DataFrame:
    """Reuse finite box statistics and reduce other columns one at a time."""
    summaries: list[pd.Series[Any]] = []
    for item in distributions:
        name = item["feature"]
        source = column_series(frame, name)
        if not is_numeric_feature(source):
            summaries.append(source.describe())
            continue
        # Numeric class labels and overrides retain a categorical chart but the
        # original-data summary still describes their physical storage.
        if item["kind"] == "categorical":
            item = distribution_for_column(source, is_target=False, task_type="regression")
        box: dict[str, float | None] = item["box"] or {}
        summaries.append(
            pd.Series(
                {
                    "count": item["count"],
                    "mean": box.get("mean"),
                    "std": box.get("std"),
                    "min": box.get("min"),
                    "25%": box.get("q1"),
                    "50%": box.get("median"),
                    "75%": box.get("q3"),
                    "max": box.get("max"),
                    "missing": item["missing"],
                    "positive_infinity": item["positive_infinity"],
                    "negative_infinity": item["negative_infinity"],
                    "undefined": item["undefined"].get("box") or item["undefined"].get("std"),
                },
                name=name,
            )
        )
    return pd.concat(summaries, axis=1).T


def _preview(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Show signed infinity as explicit text while keeping missing cells null."""
    head = frame.head(5)
    records = _records(head)
    for row, values in zip(records, head.itertuples(index=False, name=None), strict=True):
        for name, value in zip(row, values, strict=True):
            if isinstance(value, float | np.floating) and isinf(float(cast(SupportsFloat, value))):
                row[name] = "+Infinity" if value > 0 else "-Infinity"
    return records


def overview(
    df: pd.DataFrame,
    target: str,
    task_type: str,
    categorical_features: Sequence[str] | None,
    excluded: list[str],
    diagnostic: DiagnosticReport,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute original-data summaries and convert diagnostics into records."""
    missing_total = 0
    missing_cells = int(df.shape[0] * df.shape[1])
    schema: list[dict[str, Any]] = []
    distributions: list[dict[str, Any]] = []
    constant_columns: list[str] = []
    identifier_candidates: list[str] = []
    for column in column_names(df):
        series = column_series(df, column)
        non_null = int(series.notna().sum())
        missing_total += len(series) - non_null
        unique = int(series.nunique(dropna=True))
        unique_ratio = float(unique / max(non_null, 1))
        dtype = str(series.dtype)
        is_numeric = bool(pd.api.types.is_numeric_dtype(series.dtype)) and not bool(
            pd.api.types.is_bool_dtype(series.dtype)
        )
        is_forced_categorical = column in (categorical_features or [])
        role = (
            "Target"
            if column == target
            else "Excluded from feature analysis"
            if column in excluded
            else (
                "Categorical feature (override)"
                if is_forced_categorical
                else ("Numeric feature" if is_numeric else "Categorical feature")
            )
        )
        schema.append(
            {
                "feature": str(column),
                "dtype": dtype,
                "role": role,
                "non_null": non_null,
                "missing": int(series.isna().sum()),
                "missing_pct": float(series.isna().mean() * 100),
                "unique": unique,
                "unique_pct": float(unique_ratio * 100),
                "memory_bytes": int(series.memory_usage(index=False, deep=True)),
            }
        )
        if unique <= 1:
            constant_columns.append(str(column))
        if (
            column != target
            and not is_numeric
            and non_null
            and unique >= 20
            and unique_ratio >= 0.95
        ):
            identifier_candidates.append(str(column))
        distributions.append(
            {
                "feature": str(column),
                "dtype": dtype,
                "role": role,
                **distribution_for_column(
                    series,
                    is_target=(column == target),
                    task_type=task_type,
                    force_categorical=is_forced_categorical,
                ),
            }
        )

    describe = _describe_original(df, distributions)
    describe.insert(0, "Feature", describe.index.astype(str))
    describe = describe.reset_index(drop=True)

    # Always represent the original first five rows, not only rows with a valid target.
    head = _preview(df)
    column_quality = _records(diagnostic.column_report)
    feature_target = _records(diagnostic.feature_report)
    feature_feature = _records(diagnostic.pair_report)

    missing_by_column = sorted(schema, key=lambda row: row["missing"], reverse=True)
    quality = {
        "missing_cells": missing_total,
        "missing_pct": float(missing_total / max(missing_cells, 1) * 100),
        "duplicate_rows": int(df.duplicated().sum()),
        "constant_columns": constant_columns,
        "identifier_candidates": identifier_candidates,
        "all_missing_columns": [row["feature"] for row in schema if row["non_null"] == 0],
        "columns_with_missing": [row["feature"] for row in missing_by_column if row["missing"] > 0],
        "notes": list(diagnostic.summary.get("notes", [])),
    }

    return (
        {
            "shape": [int(df.shape[0]), int(df.shape[1])],
            "head": head,
            "schema": schema,
            "describe": _records(describe),
            "quality": quality,
            "feature_quality": column_quality,
        },
        distributions,
        feature_target,
        feature_feature,
    )
