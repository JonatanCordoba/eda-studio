"""Reporting builders for EDA Studio."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from eda_studio.contracts import DiagnosticReport


def assemble_report(
    df: pd.DataFrame,
    target: str,
    task_type: str,
    categorical_features: Sequence[str] | None,
    excluded: list[str],
    features: list[str],
    source_name: str,
    diagnostic: DiagnosticReport,
    signature: str,
    benchmark: dict[str, Any] | None,
    recommendation: dict[str, Any],
    overview_result: tuple[
        dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]
    ],
) -> dict[str, Any]:
    """Assemble the existing report schema from evidence and dataset overview."""
    overview, distributions, feature_target, feature_feature = overview_result
    return {
        "meta": {
            "generated_at": datetime.now(UTC).isoformat(),
            "source_name": Path(source_name).name,
            "data_signature": signature,
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "memory_bytes": int(df.memory_usage(index=True, deep=True).sum()),
            "target": target,
            "task_type": task_type,
            "features": features,
            "excluded_features": excluded,
            "diagnostics_only": True,
            "benchmark_available": benchmark is not None,
        },
        "overview": overview,
        "distributions": distributions,
        "associations": {
            "feature_target": feature_target,
            "feature_feature": feature_feature,
            "summary": diagnostic.summary,
        },
        "benchmark": benchmark,
        "recommendation": recommendation,
    }
