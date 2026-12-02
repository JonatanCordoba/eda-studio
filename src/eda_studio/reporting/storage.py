"""Reporting storage for EDA Studio."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast


def load_matching_benchmark(
    path: Path | None,
    signature: str,
    target: str,
    task_type: str,
    categorical_features: Sequence[str] | None,
    excluded_features: Sequence[str] | None,
    *,
    typed_data_signature: str | None = None,
    expected_experiment_id: str | None = None,
) -> dict[str, Any] | None:
    """Load compatible history or require the identity of a specific experiment."""
    if path is None or not path.is_file():
        return None
    try:
        decoded = decode_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(decoded, dict):
        return None
    payload = cast(dict[str, Any], decoded)
    if not _benchmark_payload_is_valid(payload) or not _experiment_matches(
        payload, typed_data_signature, expected_experiment_id
    ):
        return None
    expected_categoricals = sorted(categorical_features or [])
    saved_categoricals = sorted(payload.get("categorical_features", []))
    expected_excluded = sorted(excluded_features or [])
    saved_excluded = sorted(payload.get("excluded_features", []))
    if (
        payload.get("data_signature") != signature
        or payload.get("target") != target
        or payload.get("target_type") != task_type
        or saved_categoricals != expected_categoricals
        or saved_excluded != expected_excluded
    ):
        return None
    return payload


def benchmark_experiment_id(identity: dict[str, object]) -> str:
    """Hash the canonical JSON representation of all experiment inputs."""
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode("utf-8")).hexdigest()


def _experiment_matches(
    payload: dict[str, Any], typed_data_signature: str | None, expected: str | None
) -> bool:
    """Validate versioned provenance and distinguish it from legacy compatible history."""
    if "experiment" not in payload and "experiment_id" not in payload:
        return expected is None
    experiment: object = payload.get("experiment")
    actual: object = payload.get("experiment_id")
    if not isinstance(experiment, dict) or not isinstance(actual, str):
        return False
    identity = cast(dict[str, object], experiment)
    dataset = identity.get("typed_data_signature")
    return (
        identity.get("schema") == 1
        and isinstance(dataset, str)
        and (typed_data_signature is None or dataset == typed_data_signature)
        and all(
            identity.get(key) == payload.get(key)
            for key in (
                "data_signature",
                "target",
                "target_type",
                "categorical_features",
                "excluded_features",
            )
        )
        and actual == benchmark_experiment_id(identity)
        and (expected is None or expected == actual)
    )


def decode_json(text: str) -> object:
    """Decode JSON without ambiguous names or nonfinite numeric values."""
    return json.loads(
        text,
        object_pairs_hook=_unique_json_object,
        parse_constant=_reject_constant,
        parse_float=_parse_finite,
    )


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject duplicate keys at any object nesting level."""
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Duplicate JSON object key")
    return values


def _reject_constant(value: str) -> None:
    """Reject nonstandard NaN and Infinity tokens in cached JSON."""
    raise ValueError(f"Unsupported JSON constant: {value}")


def _parse_finite(value: str) -> float:
    """Reject JSON numbers that overflow the local floating-point representation."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Nonfinite JSON number")
    return number


def _benchmark_payload_is_valid(payload: dict[str, Any]) -> bool:
    """Check the container types consumed by identity matching and recommendations."""
    for field in ("categorical_features", "excluded_features"):
        features: object = payload.get(field, [])
        if not isinstance(features, list) or not all(
            isinstance(feature, str) for feature in cast(list[object], features)
        ):
            return False
    scores: object = payload.get("scores")
    summary: object = payload.get("summary")
    if not isinstance(summary, dict):
        return False
    metadata = cast(dict[str, object], summary)
    metric = metadata.get("primary_metric")
    if metric is not None and not isinstance(metric, str):
        return False
    return (
        isinstance(scores, list)
        and bool(cast(list[object], scores))
        and all(isinstance(score, dict) for score in cast(list[object], scores))
    )


def write_report(report: dict[str, Any], output_path: str | Path) -> Path:
    """Atomically persist strict JSON without replacing the previous file on failure."""
    destination = Path(output_path)
    with ExitStack() as stages:
        stage_report(report, destination, stages).replace(destination)
    return destination


def stage_report(report: dict[str, Any], destination: Path, stages: ExitStack) -> Path:
    """Stage strict JSON beside its destination for the caller's publication scope."""
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    destination.parent.mkdir(parents=True, exist_ok=True)
    directory = stages.enter_context(
        TemporaryDirectory(prefix=".eda-report-", dir=destination.parent)
    )
    staged = Path(directory) / "report.json"
    staged.write_text(payload, encoding="utf-8")
    return staged
