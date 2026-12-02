"""Reporting storage for EDA Studio."""

from __future__ import annotations

import json
import math
import os
from base64 import b64decode, b64encode
from collections.abc import Sequence
from contextlib import ExitStack
from fcntl import LOCK_EX, LOCK_SH, flock
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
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
    if path is None:
        return None
    try:
        contents = read_report_bytes(path)
        if contents is None:
            return None
        decoded = decode_json(contents.decode("utf-8"))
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
        staged = stage_report(report, destination, stages)
        _lock_for_write(destination, stages)
        staged.replace(destination)
    return destination


def read_report_bytes(path: Path) -> bytes | None:
    """Read the committed artifact, including after an interrupted pair write."""
    lock = _sidecar(path, "lock")
    if not lock.exists():
        contents = _read_optional(path)
        # Lock files persist. Recheck in case the first writer arrived mid-read.
        if not lock.exists():
            return contents
    with lock.open("rb") as handle:
        flock(handle, LOCK_SH)
        previous, marker = _pending_report(path)
        return previous if marker is not None and not marker.is_file() else _read_optional(path)


def publish_report_pair(
    staged_benchmark: Path, benchmark: Path, staged_analysis: Path, analysis: Path
) -> None:
    """Publish two staged reports under a shared, durable commit marker."""
    destinations = ((benchmark, staged_benchmark), (analysis, staged_analysis))
    if benchmark.resolve() == analysis.resolve():
        raise ValueError("Benchmark and analysis report outputs must be different paths.")
    with ExitStack() as locks:
        # Order by lock identity to avoid a deadlock across overlapping pairs.
        for destination in sorted((benchmark, analysis), key=lambda path: _sidecar(path, "lock")):
            _lock_for_write(destination, locks)

        transaction = Path(mkdtemp(prefix=".eda-transaction-", dir=analysis.parent.resolve()))
        marker = transaction / "committed"
        _sync_directory(transaction.parent)
        for destination, staged in destinations:
            previous = _read_optional(destination)
            journal = json.dumps(
                {
                    "previous": None if previous is None else b64encode(previous).decode("ascii"),
                    "marker": str(marker),
                }
            )
            _replace_bytes(_sidecar(destination, "pending"), journal.encode("utf-8"))
            with staged.open("rb") as contents:
                os.fsync(contents.fileno())
        for destination, staged in destinations:
            staged.replace(destination)
            _sync_directory(destination.parent)
        _replace_bytes(marker, b"")
        for destination, _ in destinations:
            _remove_pending(destination)
        marker.unlink()
        transaction.rmdir()


def _lock_for_write(path: Path, locks: ExitStack) -> None:
    """Serialize local writers and recover this artifact before changing it."""
    handle = locks.enter_context(_sidecar(path, "lock").open("ab"))
    flock(handle, LOCK_EX)
    previous, marker = _pending_report(path)
    if marker is None:
        return
    if not marker.is_file():
        if previous is None:
            path.unlink(missing_ok=True)
            _sync_directory(path.parent)
        else:
            _replace_bytes(path, previous)
    _remove_pending(path)


def _pending_report(path: Path) -> tuple[bytes | None, Path | None]:
    """Return the rollback snapshot and shared marker referenced by a journal."""
    contents = _read_optional(_sidecar(path, "pending"))
    if contents is None:
        return None, None
    decoded = decode_json(contents.decode("utf-8"))
    if not isinstance(decoded, dict):
        raise ValueError("Invalid report transaction journal")
    record = cast(dict[str, object], decoded)
    previous, marker = record.get("previous"), record.get("marker")
    if (
        not isinstance(marker, str)
        or not isinstance(previous, str | None)
        or "previous" not in record
    ):
        raise ValueError("Invalid report transaction journal")
    return (None if previous is None else b64decode(previous, validate=True)), Path(marker)


def _sidecar(path: Path, kind: str) -> Path:
    """Derive a stable private name alongside each public artifact."""
    identity = sha256(os.fsencode(path.name)).hexdigest()
    return path.parent.resolve() / f".eda-report-{identity}.{kind}"


def _read_optional(path: Path) -> bytes | None:
    """Read an existing regular artifact, including legacy JSON files."""
    if not path.is_file():
        return None
    try:
        return path.read_bytes()
    except (FileNotFoundError, IsADirectoryError):
        return None


def _replace_bytes(path: Path, contents: bytes) -> None:
    """Durably replace a journal, commit marker or recovered artifact."""
    with TemporaryDirectory(prefix=".eda-replace-", dir=path.parent) as directory:
        staged = Path(directory) / "content"
        with staged.open("wb") as handle:
            staged.chmod(0o600)
            handle.write(contents)
            handle.flush()
            os.fsync(handle.fileno())
        staged.replace(path)
        _sync_directory(path.parent)


def _remove_pending(path: Path) -> None:
    """Durably retire an artifact's reference before removing a commit marker."""
    journal = _sidecar(path, "pending")
    journal.unlink()
    _sync_directory(journal.parent)


def _sync_directory(path: Path) -> None:
    """Persist directory entries for atomic replacement and recovery."""
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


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
