"""Contracts for EDA Studio."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal, TypedDict

import pandas as pd

TargetType = Literal["classification", "regression"]


class UndefinedStatistic(TypedDict):
    """Identify an applicable statistic that could not be calculated."""

    code: str
    scope: str | tuple[str, str]
    metric: str
    support: int
    severity: Literal["info"]


@dataclass
class Recommendation:
    """A cautious, explainable shortlist rather than a guaranteed best model."""

    task_type: str
    primary_strategy: str
    candidate_models: list[str]
    encoding_guidance: list[str]
    rationale: list[str]
    caveats: list[str]
    confidence: str = "Exploratory — validate empirically"

    def to_dict(self) -> dict[str, Any]:
        """Serialize recommendation fields to a dictionary."""
        return asdict(self)


@dataclass
class DiagnosticEvidence:
    """Diagnostic results prior to recommendation generation."""

    feature_report: pd.DataFrame
    pair_report: pd.DataFrame
    column_report: pd.DataFrame
    summary: dict[str, Any]


@dataclass
class DiagnosticReport:
    """Structured results returned by :func:`diagnose_and_recommend`."""

    feature_report: pd.DataFrame
    pair_report: pd.DataFrame
    column_report: pd.DataFrame
    summary: dict[str, Any]
    recommendation: Recommendation


@dataclass
class BenchmarkReport:
    """Cross-validated baseline scores and benchmark metadata."""

    scores: pd.DataFrame
    summary: dict[str, Any]
