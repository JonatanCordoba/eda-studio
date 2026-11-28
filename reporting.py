"""Build complete, JSON-serializable EDA reports for the local web dashboard.

This module performs descriptive analysis only. It never fits predictive
models or runs cross-validation; use ``run_benchmarks.py`` explicitly for that.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from eda_studio import DiagnosticReport, diagnose_and_recommend
from recommendations import build_model_recommendation


def dataframe_signature(df: pd.DataFrame) -> str:
    """Stable content signature used to prevent stale CV results being reused."""
    hasher = hashlib.sha256()
    hasher.update("\x1f".join(map(str, df.columns)).encode("utf-8"))
    hasher.update("\x1f".join(map(str, df.dtypes)).encode("utf-8"))
    row_hashes = pd.util.hash_pandas_object(df, index=True, categorize=True)
    hasher.update(row_hashes.to_numpy(dtype="uint64").tobytes())
    return hasher.hexdigest()


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a DataFrame to JSON-safe records, mapping NaN/NaT to null."""
    if frame.empty:
        return []
    return json.loads(frame.to_json(orient="records", date_format="iso"))



def _distribution_for_column(series: pd.Series, *, is_target: bool, task_type: str,
                              force_categorical: bool = False,
                              bins: int = 24, top_categories: int = 30) -> dict[str, Any]:
    # A binary/integer class target is categorical for the target distribution.
    categorical = (
        force_categorical
        or (is_target and task_type == "classification")
        or pd.api.types.is_bool_dtype(series.dtype)
        or not pd.api.types.is_numeric_dtype(series.dtype)
    )
    if not categorical:
        values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
        if values.size == 0:
            return {
                "kind": "numeric", "count": 0, "missing": int(series.isna().sum()),
                "bins": [], "box": None,
            }
        counts, edges = np.histogram(values, bins=min(bins, max(1, int(np.sqrt(values.size)))))
        histogram = [
            {"left": float(edges[i]), "right": float(edges[i + 1]), "count": int(counts[i]),
             "label": f"{edges[i]:.3g} – {edges[i + 1]:.3g}"}
            for i in range(len(counts))
        ]
        quantiles = np.quantile(values, [0, 0.25, 0.5, 0.75, 1])
        q1, median, q3 = float(quantiles[1]), float(quantiles[2]), float(quantiles[3])
        iqr = q3 - q1
        lower_fence, upper_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        numeric_series = pd.Series(values)
        return {
            "kind": "numeric", "count": int(values.size),
            "missing": int(series.isna().sum()), "bins": histogram,
            "box": {
                "min": float(quantiles[0]), "q1": q1,
                "median": median, "q3": q3,
                "max": float(quantiles[4]), "iqr": float(iqr),
                "lower_iqr_fence": float(lower_fence), "upper_iqr_fence": float(upper_fence),
                "iqr_outlier_count": int(np.sum((values < lower_fence) | (values > upper_fence))),
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
                "skewness": float(numeric_series.skew()) if values.size > 2 else None,
                "kurtosis": float(numeric_series.kurt()) if values.size > 3 else None,
            },
        }

    value_counts = series.astype("object").where(series.notna(), "(Missing)").map(str).value_counts(dropna=False)
    all_counts = [{"category": str(key), "count": int(value)} for key, value in value_counts.items()]
    plotted = all_counts[:top_categories]
    if len(all_counts) > top_categories:
        plotted.append({"category": f"Other ({len(all_counts) - top_categories} levels)",
                        "count": int(sum(item["count"] for item in all_counts[top_categories:]))})
    return {
        "kind": "categorical", "count": int(series.notna().sum()),
        "missing": int(series.isna().sum()), "categories": all_counts,
        "plot_categories": plotted, "unique": int(series.nunique(dropna=True)),
    }


def _load_matching_benchmark(path: Path | None, signature: str,
                             target: str, task_type: str,
                             categorical_features: Sequence[str] | None,
                             excluded_features: Sequence[str] | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    expected_categoricals = sorted(categorical_features or [])
    saved_categoricals = sorted(payload.get("categorical_features", []))
    expected_excluded = sorted(excluded_features or [])
    saved_excluded = sorted(payload.get("excluded_features", []))
    if (payload.get("data_signature") != signature
            or payload.get("target") != target
            or payload.get("target_type") != task_type
            or saved_categoricals != expected_categoricals
            or saved_excluded != expected_excluded):
        return None
    return payload


def build_analysis_report(
    df: pd.DataFrame,
    target: str,
    task_type: str,
    *,
    categorical_features: Sequence[str] | None = None,
    excluded_features: Sequence[str] | None = None,
    source_name: str = "uploaded dataset",
    redundancy_threshold: float = 0.85,
    high_cardinality_threshold: int = 30,
    benchmark_path: str | Path | None = "reports/latest/benchmark.json",
) -> dict[str, Any]:
    """Create an end-to-end EDA report; no predictive model is trained here."""
    if df.empty:
        raise ValueError("The uploaded dataset has no rows.")
    if len(df.columns) < 2:
        raise ValueError("The dataset must contain a target and at least one feature.")
    if df.columns.has_duplicates:
        raise ValueError("The dataset contains duplicate column names. Rename them before analysis.")
    if target not in df.columns:
        raise ValueError(f"Target {target!r} not found. Available columns: {list(df.columns)}")
    if task_type not in {"classification", "regression"}:
        raise ValueError("task_type must be 'classification' or 'regression'.")

    excluded = list(excluded_features or [])
    if len(excluded) != len(set(excluded)):
        raise ValueError("excluded_features contains duplicate column names.")
    unknown_excluded = [column for column in excluded if column not in df.columns]
    if unknown_excluded:
        raise ValueError(f"Excluded columns not found in the dataset: {unknown_excluded}")
    if target in excluded:
        raise ValueError("The target column cannot also be excluded from the analysis.")
    features = [column for column in df.columns if column != target and column not in excluded]
    if not features:
        raise ValueError("At least one predictor must remain after exclusions.")
    invalid_categoricals = [column for column in (categorical_features or []) if column not in features]
    if invalid_categoricals:
        raise ValueError(f"Categorical overrides must be included predictors; invalid: {invalid_categoricals}")
    diagnostic: DiagnosticReport = diagnose_and_recommend(
        df, features, target, task_type,
        categorical_features=categorical_features,
        redundancy_threshold=redundancy_threshold,
        high_cardinality_threshold=high_cardinality_threshold,
    )

    signature = dataframe_signature(df)
    missing_total = int(df.isna().sum().sum())
    missing_cells = int(df.shape[0] * df.shape[1])
    schema: list[dict[str, Any]] = []
    distributions: list[dict[str, Any]] = []
    constant_columns: list[str] = []
    identifier_candidates: list[str] = []
    for column in df.columns:
        series = df[column]
        non_null = int(series.notna().sum())
        unique = int(series.nunique(dropna=True))
        unique_ratio = float(unique / max(non_null, 1))
        dtype = str(series.dtype)
        is_numeric = bool(pd.api.types.is_numeric_dtype(series.dtype)) and not bool(pd.api.types.is_bool_dtype(series.dtype))
        is_forced_categorical = column in (categorical_features or [])
        role = (
            "Target" if column == target else
            "Excluded from feature analysis" if column in excluded else
            ("Categorical feature (override)" if is_forced_categorical else
             ("Numeric feature" if is_numeric else "Categorical feature"))
        )
        schema.append({
            "feature": str(column), "dtype": dtype, "role": role,
            "non_null": non_null, "missing": int(series.isna().sum()),
            "missing_pct": float(series.isna().mean() * 100),
            "unique": unique, "unique_pct": float(unique_ratio * 100),
            "memory_bytes": int(series.memory_usage(index=False, deep=True)),
        })
        if unique <= 1:
            constant_columns.append(str(column))
        if column != target and not is_numeric and non_null and unique >= 20 and unique_ratio >= 0.95:
            identifier_candidates.append(str(column))
        distributions.append({
            "feature": str(column), "dtype": dtype, "role": role,
            **_distribution_for_column(
                series, is_target=(column == target), task_type=task_type,
                force_categorical=is_forced_categorical,
            ),
        })

    describe = df.describe(include="all").T
    describe.insert(0, "Feature", describe.index.astype(str))
    describe = describe.reset_index(drop=True)

    # Always represent the original first five rows, not only rows with a valid target.
    head = _records(df.head(5))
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

    benchmark_file = Path(benchmark_path) if benchmark_path is not None else None
    benchmark = _load_matching_benchmark(
        benchmark_file, signature, target, task_type, categorical_features, excluded
    )
    recommendation = build_model_recommendation(diagnostic, benchmark)

    return {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source_name": Path(source_name).name,
            "data_signature": signature,
            "rows": int(df.shape[0]), "columns": int(df.shape[1]),
            "memory_bytes": int(df.memory_usage(index=True, deep=True).sum()),
            "target": target, "task_type": task_type,
            "features": features,
            "excluded_features": excluded,
            "diagnostics_only": True,
            "benchmark_available": benchmark is not None,
        },
        "overview": {
            "shape": [int(df.shape[0]), int(df.shape[1])],
            "head": head,
            "schema": schema,
            "describe": _records(describe),
            "quality": quality,
            "feature_quality": column_quality,
        },
        "distributions": distributions,
        "associations": {
            "feature_target": feature_target,
            "feature_feature": feature_feature,
            "summary": diagnostic.summary,
        },
        "benchmark": benchmark,
        "recommendation": recommendation,
    }


def write_report(report: dict[str, Any], output_path: str | Path) -> Path:
    """Write a UTF-8 JSON report, preserving nulls for undefined metrics."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return destination


def read_dataset(path: str | Path) -> pd.DataFrame:
    """Read a CSV dataset with predictable NA parsing and helpful errors."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Dataset does not exist: {source}")
    try:
        frame = pd.read_csv(source, low_memory=False)
    except Exception as exc:  # pandas raises several parser/encoding exceptions
        raise ValueError(f"Could not read CSV {source}: {exc}") from exc
    if frame.empty:
        raise ValueError(f"Dataset is empty: {source}")
    if frame.columns.has_duplicates:
        duplicates = frame.columns[frame.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate column names found: {duplicates}")
    return frame
