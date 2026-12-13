"""Application for EDA Studio."""

from __future__ import annotations

import json
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any, cast

import pandas as pd
from sklearn.model_selection import GroupKFold

from eda_studio.contracts import BenchmarkReport, DiagnosticReport, TargetType
from eda_studio.data.schema import (
    check_sparse_budget,
    column_names,
    column_series,
    dataframe_signature,
    parse_task_type,
    require_series,
    string_values,
    typed_dataframe_signature,
)
from eda_studio.diagnostics.profiling import overview
from eda_studio.diagnostics.strategies import diagnose
from eda_studio.modeling.benchmarking import benchmark_candidates
from eda_studio.modeling.metrics import binary_ranking
from eda_studio.modeling.recommendations import build_model_recommendation, recommend
from eda_studio.reporting.builders import assemble_report
from eda_studio.reporting.storage import (
    benchmark_experiment_id,
    load_matching_benchmark,
    publish_report_pair,
    stage_report,
)


def diagnose_and_recommend(
    df: pd.DataFrame,
    features: Sequence[str],
    target: str,
    target_type: TargetType,
    *,
    categorical_features: Sequence[str] | None = None,
    redundancy_threshold: float = 0.85,
    high_cardinality_threshold: int = 30,
    n_neighbors: int = 3,
    random_state: int = 42,
    max_pairwise_features: int = 100,
) -> DiagnosticReport:
    """Coordinate diagnostics and read-only recommendations; never fit a model."""
    evidence = diagnose(
        df,
        features,
        target,
        target_type,
        categorical_features=categorical_features,
        redundancy_threshold=redundancy_threshold,
        high_cardinality_threshold=high_cardinality_threshold,
        n_neighbors=n_neighbors,
        random_state=random_state,
        max_pairwise_features=max_pairwise_features,
    )
    summary = evidence.summary
    numeric_set = set(
        string_values(
            require_series(
                evidence.column_report.loc[
                    column_series(evidence.column_report, "Type") == "Numeric", "Feature"
                ]
            )
        )
    )
    numeric = [col for col in features if col in numeric_set]
    categorical = [col for col in features if col not in numeric_set]
    recommendation = recommend(
        target_type,
        summary["n_rows_used"],
        summary["n_features"],
        numeric,
        categorical,
        summary["high_cardinality_features"],
        summary["class_count"],
        summary["class_imbalance_ratio"],
    )
    return DiagnosticReport(
        evidence.feature_report,
        evidence.pair_report,
        evidence.column_report,
        summary,
        recommendation,
    )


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
    expected_experiment_id: str | None = None,
) -> dict[str, Any]:
    """Create an end-to-end EDA report; no predictive model is trained here."""
    features, excluded = _report_features(
        df, target, task_type, categorical_features, excluded_features
    )

    diagnostic: DiagnosticReport = diagnose_and_recommend(
        df,
        features,
        target,
        parse_task_type(task_type),
        categorical_features=categorical_features,
        redundancy_threshold=redundancy_threshold,
        high_cardinality_threshold=high_cardinality_threshold,
    )

    signature = dataframe_signature(df)
    benchmark = load_matching_benchmark(
        Path(benchmark_path) if benchmark_path is not None else None,
        signature,
        target,
        task_type,
        categorical_features,
        excluded,
        typed_data_signature=typed_dataframe_signature(df, signature),
        expected_experiment_id=expected_experiment_id,
    )
    if benchmark and any(
        "Mean Average Precision" in row or "Mean Roc Auc" in row for row in benchmark["scores"]
    ):
        design: object = benchmark.get("experiment", {}).get("design")
        expected = binary_ranking(parse_task_type(task_type), column_series(df, target))
        if (
            not isinstance(design, dict)
            or cast(dict[str, object], design).get("binary_ranking") != expected
        ):
            benchmark = None
    recommendation = build_model_recommendation(diagnostic, benchmark)
    report = assemble_report(
        df,
        target,
        task_type,
        categorical_features,
        excluded,
        features,
        source_name,
        diagnostic,
        signature,
        benchmark,
        recommendation,
        overview(df, target, task_type, categorical_features, excluded, diagnostic),
    )
    report["meta"]["benchmark_match"] = (
        ("exact_experiment" if expected_experiment_id else "compatible_history")
        if benchmark is not None
        else None
    )
    return report


def print_report(report: DiagnosticReport) -> None:
    """Print a compact, human-readable summary of a diagnostic report."""
    summary = report.summary
    print("=" * 78)
    print(f"DATASET DIAGNOSTICS — {summary['target_type'].upper()}")
    print("=" * 78)
    print(
        f"Rows used: {summary['n_rows_used']:,} | Features: {summary['n_features']} "
        f"(numeric={summary['n_numeric_features']}, categorical={summary['n_categorical_features']})"
    )
    print(
        f"High-cardinality categorical features: {summary['high_cardinality_features'] or 'None'}"
    )
    print("\nFEATURE\u2013TARGET REPORT (top by Mutual Information)")
    print(report.feature_report.to_string(index=False))
    print("\nFEATURE-PAIR ASSOCIATIONS")
    if report.pair_report.empty:
        print("No feature pairs to report.")
    else:
        print(report.pair_report.to_string(index=False))
    print("\nRECOMMENDATION")
    print(report.recommendation.primary_strategy)
    for candidate in report.recommendation.candidate_models:
        print(f"  - {candidate}")
    print("\nConfidence:", report.recommendation.confidence)
    print("=" * 78)


def run_benchmark(
    frame: pd.DataFrame,
    target: str,
    task: TargetType,
    *,
    source_name: str,
    categorical: Sequence[str],
    exclude: Sequence[str],
    group_column: str | None,
    cv_splits: int,
    tree_estimators: int,
    output: Path,
    report_output: Path,
) -> tuple[BenchmarkReport, Path, Path]:
    """Run one explicitly requested benchmark and refresh its report."""
    if target not in frame:
        raise ValueError(f"Target {target!r} does not exist in {source_name}.")
    if output.resolve() == report_output.resolve():
        raise ValueError("Benchmark and analysis report outputs must be different paths.")
    check_sparse_budget(len(frame), frame.dtypes)
    excluded = list(exclude)
    if target in excluded:
        raise ValueError("The target column cannot be excluded.")
    groups: list[object] | None = None
    cv = None
    if group_column is not None:
        if group_column == target:
            raise ValueError("The target column cannot also be the group column.")
        if group_column not in frame.columns:
            raise ValueError(f"Group column {group_column!r} not found.")
        groups = list(cast(Sequence[object], column_series(frame, group_column).tolist()))
        if group_column not in excluded:
            excluded.append(group_column)
        cv = GroupKFold(n_splits=cv_splits)
    features, excluded = _report_features(frame, target, task, categorical, excluded)
    signature = dataframe_signature(frame)

    try:
        result = benchmark_candidates(
            frame,
            features,
            target,
            task,
            categorical_features=categorical,
            cv_splits=cv_splits,
            tree_estimators=tree_estimators,
            cv=cv,
            groups=groups,
        )
    except ValueError as exc:
        raise ValueError(f"Benchmark could not be run: {exc}") from None
    dataset_identity = {
        "data_signature": signature,
        "target": target,
        "target_type": task,
        "categorical_features": sorted(categorical),
        "excluded_features": sorted(excluded),
    }
    summary = dict(result.summary)
    experiment: dict[str, object] = {
        **dataset_identity,
        "schema": 1,
        "typed_data_signature": typed_dataframe_signature(frame, signature),
        "features": features,
        "group_column": group_column,
        "design": summary.pop("experiment_design"),
    }
    experiment_id = benchmark_experiment_id(experiment)
    payload = {
        **dataset_identity,
        "experiment": experiment,
        "experiment_id": experiment_id,
        "scores": _score_records(result.scores),
        "summary": summary,
    }
    destination = Path(output)
    report_path = Path(report_output)
    with ExitStack() as stages:
        staged_benchmark = stage_report(payload, destination, stages)
        report = build_analysis_report(
            frame,
            target,
            task,
            categorical_features=categorical,
            excluded_features=excluded,
            source_name=source_name,
            benchmark_path=staged_benchmark,
            expected_experiment_id=experiment_id,
        )
        staged_dashboard = stage_report(report, report_path, stages)
        publish_report_pair(staged_benchmark, destination, staged_dashboard, report_path)
    return result, destination, report_path


def _report_features(
    df: pd.DataFrame,
    target: str,
    task_type: str,
    categorical_features: Sequence[str] | None,
    excluded_features: Sequence[str] | None,
) -> tuple[list[str], list[str]]:
    """Validate report input and return predictor and exclusion lists."""
    if df.empty:
        raise ValueError("The uploaded dataset has no rows.")
    if len(df.columns) < 2:
        raise ValueError("The dataset must contain a target and at least one feature.")
    if df.columns.has_duplicates:
        raise ValueError(
            "The dataset contains duplicate column names. Rename them before analysis."
        )
    if target not in df.columns:
        raise ValueError(f"Target {target!r} not found. Available columns: {list(df.columns)}")
    parse_task_type(task_type)

    excluded = _unique_report_columns(excluded_features, "excluded_features")
    unknown_excluded = [column for column in excluded if column not in df.columns]
    if unknown_excluded:
        raise ValueError(f"Excluded columns not found in the dataset: {unknown_excluded}")
    if target in excluded:
        raise ValueError("The target column cannot also be excluded from the analysis.")
    features = [
        column for column in column_names(df) if column != target and column not in excluded
    ]
    if not features:
        raise ValueError("At least one predictor must remain after exclusions.")
    categorical = _unique_report_columns(categorical_features, "categorical_features")
    invalid_categoricals = [column for column in categorical if column not in features]
    if invalid_categoricals:
        raise ValueError(
            f"Categorical overrides must be included predictors; invalid: {invalid_categoricals}"
        )
    return features, excluded


def _unique_report_columns(columns: Sequence[str] | None, field: str) -> list[str]:
    """Validate each report selection as a list of unique column names."""
    result = list(columns or [])
    if len(result) != len(set(result)):
        raise ValueError(f"{field} contains duplicate column names.")
    return result


def _score_records(scores: pd.DataFrame) -> list[dict[str, Any]]:
    """Serialize a benchmark score frame to records, preserving null values."""
    encoded = scores.to_json(orient="records")
    return cast(list[dict[str, Any]], json.loads(encoded))
