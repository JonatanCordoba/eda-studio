"""Verify one complete, independently captured Mutmut campaign and enforce its gates."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import cast

from critical_inventory import inventory
from mutation_dispositions import approved_exclusions
from mutation_evidence import (
    TOOL_VERSION,
    Mutation,
    candidate_files,
    inventory_hash,
    load_metadata,
    load_report,
    require_version,
    verify_generated,
)
from mutation_reviews import reviewed_survivors
from verify_support import file_hash, load_json


def witnesses(workspace: Path, outcomes: dict[str, Mutation]) -> dict[str, str]:
    """Verify the worker recorded a pytest call result for each resolved outcome."""
    records = workspace / "witnesses"
    actual = {path.stem: path for path in records.glob("*.json")}
    resolved = {name for name, mutation in outcomes.items() if mutation.exit_code in (0, 1)}
    if actual.keys() - outcomes.keys() or resolved - actual.keys():
        raise ValueError("Missing or foreign pytest worker evidence")
    hashes: dict[str, str] = {}
    for name, path in sorted(actual.items()):
        hashes[name] = file_hash(path)
        record = load_json(path)
        mutation = outcomes[name]
        if record.get("mutation") != name or type(record.get("exit_code")) is not int:
            raise ValueError(f"Invalid pytest worker evidence: {name}")
        # A timeout can fire after pytest writes its evidence but before the worker exits.
        if mutation.exit_code in (0, 1) and record["exit_code"] != mutation.exit_code:
            raise ValueError(f"Pytest worker evidence contradicts raw metadata: {name}")
        if mutation.exit_code in (0, 1):
            _check_call_evidence(name, record.get("outcomes"), mutation.exit_code)
    return hashes


def _check_call_evidence(name: str, value: object, exit_code: int) -> None:
    """Verify a call-stage failure or at least one passing, executed pytest test."""
    if not isinstance(value, list) or not value:
        raise ValueError(f"No executed tests for mutation: {name}")
    outcomes = cast(list[object], value)
    statuses: set[str] = set()
    for row in outcomes:
        if not isinstance(row, list):
            raise ValueError(f"Invalid test-call evidence: {name}")
        row = cast(list[object], row)
        if (
            len(row) != 3
            or not isinstance(row[0], str)
            or not row[0]
            or row[1] != "call"
            or row[2] not in ("passed", "failed")
        ):
            raise ValueError(f"Invalid test-call evidence: {name}")
        statuses.add(cast(str, row[2]))
    if ("failed" if exit_code else "passed") not in statuses or (
        not exit_code and "failed" in statuses
    ):
        raise ValueError(f"Test-call outcomes contradict raw metadata: {name}")


def validate_manifest(
    manifest_path: Path,
    report: Path,
    root: Path,
    mutations: dict[str, Mutation],
    raw_hashes: dict[str, str],
) -> None:
    """Bind the campaign outputs to the immutable inputs and successful full command."""
    manifest = load_json(manifest_path)
    original = load_json(manifest_path.parent / "start.json")
    candidate = candidate_files(root)
    if (
        manifest.get("candidate") != candidate
        or original.get("candidate") != candidate
        or manifest.get("start_sha256") != file_hash(manifest_path.parent / "start.json")
    ):
        raise ValueError("Candidate identity differs from the campaign inputs")
    worker_count = original.get("workers")
    if (
        original.get("schema") != 1
        or original.get("mutmut") != TOOL_VERSION
        or original.get("python") != "3.12.1"
        or original.get("scope") != "full"
        or original.get("selectors") != []
        or type(worker_count) is not int
        or worker_count < 1
        or original.get("run") != ["run", "--max-children", str(worker_count)]
        or original.get("results") != ["results", "--all", "true"]
        or type(manifest.get("run_exit_code")) is not int
        or type(manifest.get("results_exit_code")) is not int
        or manifest.get("run_exit_code") != 0
        or manifest.get("results_exit_code") != 0
        or manifest.get("completed") is not True
    ):
        raise ValueError("A completed independent full Mutmut 3.3.1 campaign is required")
    start_time = original.get("started_at")
    finish_time = manifest.get("finished_at")
    if not isinstance(start_time, str) or not isinstance(finish_time, str):
        raise ValueError("Missing campaign timestamps")
    started = datetime.fromisoformat(start_time)
    finished = datetime.fromisoformat(finish_time)
    if started.tzinfo is None or finished.tzinfo is None or started > finished:
        raise ValueError("Invalid campaign timestamps")
    hashes = {
        "report_sha256": file_hash(report),
        "run_log_sha256": file_hash(manifest_path.parent / "run.log"),
        "inventory_sha256": inventory_hash(mutations),
        "raw_files": raw_hashes,
        "witnesses": witnesses(manifest_path.parent, mutations),
    }
    for key, expected in hashes.items():
        if manifest.get(key) != expected:
            raise ValueError(f"Campaign artifact integrity check failed: {key}")


def check_scores(
    outcomes: dict[str, Mutation],
    critical: set[str],
    dispositions: dict[str, str],
    root: Path | None = None,
    registered: set[str] | None = None,
) -> None:
    """Report raw counts and apply exact scores and the critical-survivor gate."""
    errors: list[str] = []
    summaries: dict[str, tuple[dict[str, object], set[str]]] = {}
    for label, scope, minimum in (
        ("overall", set(outcomes), 90),
        ("critical", critical, 95),
    ):
        raw = Counter(str(outcomes[name].exit_code) for name in scope)
        excluded = scope & dispositions.keys()
        valid = scope - excluded
        killed = sum(outcomes[name].exit_code == 1 for name in valid)
        survived = sum(outcomes[name].exit_code == 0 for name in valid)
        unresolved = len(valid) - killed - survived
        denominator = killed + survived
        survivors = {name for name in valid if outcomes[name].exit_code == 0}
        summary: dict[str, object] = {
            "raw_exit_codes": dict(raw),
            "approved_dispositions": dict(Counter(dispositions[name] for name in excluded)),
            "killed": killed,
            "survived": survived,
            "unresolved": unresolved,
            "denominator": denominator,
        }
        summaries[label] = (summary, survivors)
        if unresolved:
            errors.append(f"{label}: {unresolved} unresolved valid outcomes")
        if not denominator or killed * 100 < minimum * denominator:
            errors.append(f"{label}: {killed}/{denominator} falls below {minimum}%")
    conflicts = set(dispositions) | (registered or set())
    permitted: set[str] = (
        reviewed_survivors(root, outcomes, conflicts) if root is not None else set()
    )
    for label, (summary, survivors) in summaries.items():
        blocking = survivors - permitted
        summary["accepted_survivors"] = sorted(survivors & permitted)
        summary["blocking_critical"] = sorted(blocking & critical)
        print(label, json.dumps(summary, sort_keys=True))
        if label == "critical" and blocking:
            errors.append(
                f"critical: {len(blocking)} survivors require remediation or exact owner review"
            )
    if errors:
        raise ValueError("\n".join(errors))


def evaluate(
    report: Path,
    metadata: Path,
    manifest: Path,
    root: Path = Path("."),
    dispositions: Path | None = None,
) -> None:
    """Validate the same-run raw results and evaluate all blocking mutation outcomes."""
    if sys.version_info[:3] != (3, 12, 1):
        raise ValueError("Mutation verification requires Python 3.12.1")
    require_version()
    scope = inventory(root)
    outcomes, raw_hashes = load_metadata(metadata, set(scope))
    load_report(report, outcomes)
    validate_manifest(manifest, report, root, outcomes, raw_hashes)
    verify_generated(root, raw_hashes, set(scope))
    critical = {
        name
        for name, mutation in outcomes.items()
        if (functions := scope[mutation.source]) is None or mutation.function in functions
    }
    registered: set[str] = set()
    exclusions = approved_exclusions(
        dispositions, outcomes, file_hash(root / "uv.lock"), root, registered=registered
    )
    check_scores(outcomes, critical, exclusions, root, registered)


def main() -> None:
    """Require matching manifest and raw metadata for the selected report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--dispositions", type=Path, default=Path(__file__).with_name("mutation-dispositions.json")
    )
    args = parser.parse_args()
    try:
        evaluate(
            cast(Path, args.report),
            cast(Path, args.metadata),
            cast(Path, args.manifest),
            cast(Path, args.root),
            cast(Path | None, args.dispositions),
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
