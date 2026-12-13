"""Verify fail-closed evidence handling on small synthetic campaigns."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from coverage_gate import evaluate as evaluate_coverage
from critical_inventory import (
    CRITICAL_FUNCTIONS,
    CRITICAL_MODULES,
    GENERAL_FUNCTIONS,
    PACKAGE_MARKERS,
    inventory,
)
from mutation_dispositions import approved_exclusions, variant_evidence
from mutation_evidence import Mutation, candidate_files, inventory_hash, load_metadata, load_report
from mutation_gate import check_scores, validate_manifest
from mutation_proofs import maintained_inputs, proof_digest
from verify_support import file_hash

ROOT = Path(__file__).resolve().parents[2]
SOURCE = "src/eda_studio/data/schema.py"
MUTANT = "eda_studio.data.schema.x_validate__mutmut_1"


def _save(path: Path, record: object) -> None:
    """Write one small synthetic evidence record."""
    path.write_text(json.dumps(record), encoding="utf-8")


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """Generate one synthetic metadata record and matching Python definitions."""
    generated = tmp_path / SOURCE
    generated.parent.mkdir(parents=True)
    generated.write_text(
        "def x_validate__mutmut_orig():\n    return 1\ndef x_validate__mutmut_1():\n    return 2\n",
        encoding="utf-8",
    )
    return tmp_path


@pytest.mark.parametrize(
    ("code", "reported", "expected"),
    [
        (0, "survived", "survived"),
        (1, "killed", "killed"),
        (3, "killed", "killed"),
        (-24, "timeout", "timeout"),
        (-11, "segfault", "segfault"),
        (33, "no tests", "no tests"),
        (None, "not checked", "not checked"),
        (1, "survived", None),
        (0, "arbitrary", None),
    ],
)
def test_report_requires_matching_raw_code(
    workspace: Path,
    code: int | None,
    reported: str,
    expected: str | None,
) -> None:
    """Correlate tool labels to raw exits before applying score semantics."""
    report = workspace / "results.txt"
    report.write_text(f"    {MUTANT}: {reported}\n", encoding="utf-8")
    _save(
        (workspace / SOURCE).with_suffix(".py.meta"),
        {"exit_code_by_key": {MUTANT: code}, "hash_by_function_name": {}},
    )
    raw, _ = load_metadata(workspace, {SOURCE})
    if expected is None:
        with pytest.raises(ValueError, match="disagrees"):
            load_report(report, raw)
    else:
        assert load_report(report, raw) == {MUTANT: expected}


@pytest.mark.parametrize("failure", ["missing", "duplicate", "unknown", "boolean", "hidden"])
def test_metadata_rejects_invalid_inventory(workspace: Path, failure: str) -> None:
    """Reject missing reports, repeated fields, unrecognized exits and dropped variants."""
    metadata = (workspace / SOURCE).with_suffix(".py.meta")
    raw_by_failure = {
        "duplicate": f'"{MUTANT}":0,"{MUTANT}":1',
        "unknown": f'"{MUTANT}":-999',
        "boolean": f'"{MUTANT}":true',
        "hidden": "",
    }
    if failure != "missing":
        metadata.write_text(
            '{"hash_by_function_name":{},"exit_code_by_key":{' + raw_by_failure[failure] + "}}",
            encoding="utf-8",
        )
    with pytest.raises(ValueError):
        load_metadata(workspace, {SOURCE})


@pytest.mark.parametrize("code", [2, 3, 5, 33, 35, -11, -24, None])
def test_unresolved_never_counts_as_killed(code: int | None) -> None:
    """A scanner label or worker crash cannot turn unresolved outcomes into behavioral kills."""
    with pytest.raises(ValueError, match="1 unresolved"):
        check_scores({MUTANT: Mutation(SOURCE, "validate", "", "", code)}, {MUTANT}, {})


def test_scores_are_exact_and_critical_survivors_still_block() -> None:
    """Enforce the overall score boundary and the independent critical survivor rule."""
    outcomes = {
        str(i): Mutation(SOURCE, "validate", "", "", 1 if i < 90 else 0) for i in range(100)
    }
    check_scores(outcomes, {"0"}, {})
    with pytest.raises(ValueError, match="survivors require"):
        check_scores(outcomes, set(outcomes) - {str(i) for i in range(90, 99)}, {})
    outcomes["89"] = outcomes["90"]
    with pytest.raises(ValueError, match="89/100"):
        check_scores(outcomes, {"0"}, {})


def test_disposition_checks_approval_proof_and_exact_variant(tmp_path: Path) -> None:
    """Exclude only an owner-approved exact variant with complete supporting evidence."""
    record = Mutation(SOURCE, "validate", "def f():\n    return 1\n", "def g():\n    return 2\n", 0)
    lock = file_hash(ROOT / "uv.lock")
    dependencies = {"repo/" + SOURCE: file_hash(ROOT / SOURCE)}
    entry = {
        "proof_dependency_fingerprints": dependencies,
        **variant_evidence(record),
        "source_sha256": file_hash(ROOT / SOURCE),
        "mutation": MUTANT,
        "disposition": "equivalent",
        "state": "owner-approved",
        "date": "2026-11-30",
        "reason": "Synthetic proof",
        "supported_domain": "Synthetic domain",
        "dependencies": "No package dependencies",
        "reproduction": "Synthetic review fixture",
        "reviewer": "Owner",
        "owner_approval": "Synthetic approval fixture",
    }
    path = tmp_path / "dispositions.json"
    registry: dict[str, object] = {
        "schema": 2,
        "mutmut": "3.3.1",
        "python": "3.12.1",
        "lock_sha256": lock,
        "maintained_sha256": proof_digest(maintained_inputs(ROOT)),
        "proof_inputs": dependencies,
        "exclusions": [entry],
        "proof_sha256": proof_digest([dependencies, [entry]]),
    }
    _save(path, registry)
    assert approved_exclusions(path, {MUTANT: record}, lock, ROOT) == {MUTANT: "equivalent"}
    assert approved_exclusions(path, {MUTANT: replace(record, exit_code=1)}, lock, ROOT) == {}
    with pytest.raises(ValueError, match="unresolved mutation"):
        approved_exclusions(path, {MUTANT: replace(record, exit_code=5)}, lock, ROOT)
    with pytest.raises(ValueError, match="lock identity"):
        approved_exclusions(path, {MUTANT: record}, "new-lock", ROOT)
    for field, replacement in (
        ("state", "pending"),
        ("owner_approval", ""),
        ("diff", "stale"),
        ("original_sha256", "stale"),
        ("variant_sha256", "stale"),
        ("source_sha256", "stale"),
    ):
        changed = [entry | {field: replacement}]
        _save(
            path,
            registry
            | {"exclusions": changed, "proof_sha256": proof_digest([dependencies, changed])},
        )
        with pytest.raises(ValueError):
            approved_exclusions(path, {MUTANT: record}, lock, ROOT)

    for key, value in (
        ("maintained_sha256", "stale"),
        ("proof_sha256", "stale"),
        ("exclusions", list[object]()),
        ("python", "3.12.2"),
        ("mutmut", "3.3.2"),
        ("schema", True),
        ("proof_inputs", dict[str, str]()),
    ):
        _save(path, registry | {key: value})
        with pytest.raises(ValueError):
            approved_exclusions(path, {MUTANT: record}, lock, ROOT)
    with pytest.raises(ValueError, match="Missing disposition"):
        approved_exclusions(None, {MUTANT: record}, lock, ROOT)
    for identity in (
        "/home/reviewer/source.py",
        "repo/../uv.lock",
        "repo/uv.lock",
        "package/pandas/core/series.py",
        "stdlib/json/__init__.py",
        "external/unknown",
    ):
        refs = dependencies | {identity: "0" * 64}
        _save(
            path, registry | {"proof_inputs": refs, "proof_sha256": proof_digest([refs, [entry]])}
        )
        with pytest.raises(ValueError):
            approved_exclusions(path, {MUTANT: record}, lock, ROOT)
    history = dependencies | {"archive/original/probe.py": "1" * 64}
    _save(
        path, registry | {"proof_inputs": history, "proof_sha256": proof_digest([history, [entry]])}
    )
    assert approved_exclusions(path, {MUTANT: record}, lock, ROOT) == {MUTANT: "equivalent"}
    for rows in ([entry, entry], [entry | {"proof_dependency_fingerprints": {}}]):
        _save(
            path,
            registry | {"exclusions": rows, "proof_sha256": proof_digest([dependencies, rows])},
        )
        with pytest.raises(ValueError):
            approved_exclusions(path, {MUTANT: record}, lock, ROOT)


@pytest.mark.parametrize(
    ("body", "exit_code"),
    [
        ("def test_behavior():\n    assert True\n", 0),
        ("def test_behavior():\n    assert False\n", 1),
        ("def test_behavior(missing_fixture):\n    assert True\n", 3),
        ("import pytest\n\n@pytest.mark.skip\ndef test_behavior():\n    pass\n", 5),
    ],
)
def test_worker_distinguishes_call_failures_and_harness_errors(
    tmp_path: Path, body: str, exit_code: int
) -> None:
    """Verify the plugin with pytest itself instead of simulating pytest status semantics."""
    test = tmp_path / "test_synthetic.py"
    test.write_text('"""Synthetic mutation worker tests."""\n\n' + body, encoding="utf-8")
    result = subprocess.run(  # noqa: S603 -- installed pytest on a synthetic test
        [sys.executable, "-m", "pytest", "-q", "-p", "mutation_pytest", str(test)],
        cwd=tmp_path,
        env=os.environ
        | {
            "PYTEST_ADDOPTS": "",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "PYTHONPATH": str(ROOT / "scripts"),
            "EDA_MUTATION_WITNESSES": str(tmp_path),
            "MUTANT_UNDER_TEST": MUTANT,
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert result.returncode == exit_code, result.stdout + result.stderr
    witness = cast(dict[str, object], json.loads((tmp_path / f"{MUTANT}.json").read_text()))
    assert witness["exit_code"] == exit_code


@pytest.fixture
def inventoried_package(tmp_path: Path) -> Path:
    """Create a small synthetic package mirroring the reviewed inventory."""
    package = tmp_path / "src" / "eda_studio"
    for name in CRITICAL_MODULES.keys() | CRITICAL_FUNCTIONS.keys() | PACKAGE_MARKERS:
        source = package / name
        source.parent.mkdir(parents=True, exist_ok=True)
        functions = CRITICAL_FUNCTIONS.get(name, {}).keys() | GENERAL_FUNCTIONS.get(name, set())
        source.write_text(
            '"""Synthetic inventory module."""\n'
            + "".join(f"\ndef {function}():\n    pass\n" for function in sorted(functions)),
            encoding="utf-8",
        )
    return tmp_path


def test_critical_inventory_rejects_new_module_or_unclassified_function(
    inventoried_package: Path,
) -> None:
    """Ensure the inventory cannot silently leave new executable production code out."""
    tmp_path = inventoried_package
    package = tmp_path / "src" / "eda_studio"
    assert inventory(tmp_path)["src/eda_studio/server.py"] is None
    new = package / "new.py"
    new.write_text('"""Unreviewed module."""\n', encoding="utf-8")
    with pytest.raises(ValueError, match="unclassified=.*new.py"):
        inventory(tmp_path)
    new.unlink()
    with (package / "application.py").open("a", encoding="utf-8") as output:
        output.write("\ndef new_function():\n    pass\n")
    with pytest.raises(ValueError, match="Function inventory differs"):
        inventory(tmp_path)


def test_manifest_rejects_stale_candidate_same_inventory_and_targeted_scope(tmp_path: Path) -> None:
    """Reject a changed test or report even though the mutation IDs are unchanged."""
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    root = tmp_path / "candidate"
    (root / "tests").mkdir(parents=True)
    test = root / "tests" / "test_example.py"
    test.write_text("original test", encoding="utf-8")
    candidate = candidate_files(root)
    (evidence / "witnesses").mkdir()
    witness = evidence / "witnesses" / f"{MUTANT}.json"
    _save(
        witness,
        {
            "mutation": MUTANT,
            "exit_code": 1,
            "outcomes": [["tests/test_example.py::test_sample", "call", "failed"]],
        },
    )
    report = evidence / "results.txt"
    report.write_text(f"    {MUTANT}: killed\n", encoding="utf-8")
    log = evidence / "run.log"
    log.write_text("a complete synthetic run", encoding="utf-8")
    start = evidence / "start.json"
    baseline = {
        "schema": 1,
        "candidate": candidate,
        "mutmut": "3.3.1",
        "python": "3.12.1",
        "scope": "full",
        "selectors": [],
        "workers": 1,
        "started_at": "2026-11-30T12:00:00+00:00",
        "run": ["run", "--max-children", "1"],
        "results": ["results", "--all", "true"],
    }
    _save(start, baseline)
    mutations = {MUTANT: Mutation(SOURCE, "validate", "", "", 1)}
    manifest = evidence / "manifest.json"
    record = {
        "candidate": candidate,
        "completed": True,
        "finished_at": "2026-11-30T12:10:00+00:00",
        "start_sha256": file_hash(start),
        "run_exit_code": 0,
        "results_exit_code": 0,
        "report_sha256": file_hash(report),
        "run_log_sha256": file_hash(log),
        "inventory_sha256": inventory_hash(mutations),
        "raw_files": {},
        "witnesses": {MUTANT: file_hash(witness)},
    }
    _save(manifest, record)
    validate_manifest(manifest, report, root, mutations, {})

    for invalid in (
        {"completed": False},
        {"run_exit_code": False},
        {"witnesses": dict[str, str]()},
    ):
        _save(manifest, record | invalid)
        with pytest.raises(ValueError):
            validate_manifest(manifest, report, root, mutations, {})
    _save(manifest, record)
    witness.unlink()
    with pytest.raises(ValueError, match="Missing or foreign"):
        validate_manifest(manifest, report, root, mutations, {})
    _save(
        witness,
        {
            "mutation": MUTANT,
            "exit_code": 1,
            "outcomes": [["tests/test_example.py::test_sample", "call", "failed"]],
        },
    )

    test.write_text("changed test", encoding="utf-8")
    with pytest.raises(ValueError, match="Candidate identity"):
        validate_manifest(manifest, report, root, mutations, {})
    test.write_text("original test", encoding="utf-8")

    report.write_text(f"{MUTANT}: killed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="report_sha256"):
        validate_manifest(manifest, report, root, mutations, {})

    _save(start, baseline | {"scope": "targeted"})
    _save(manifest, record | {"start_sha256": file_hash(start)})
    with pytest.raises(ValueError, match="independent full"):
        validate_manifest(manifest, report, root, mutations, {})


def _coverage_entry(*, covered: bool = True) -> dict[str, object]:
    """Create one synthetic statement and branch for each reviewed coverage entry."""
    return {
        "excluded_lines": [],
        "executed_lines": [1] if covered else [],
        "missing_lines": [] if covered else [1],
        "executed_branches": [[1, 2]] if covered else [],
        "missing_branches": [] if covered else [[1, 2]],
        "summary": {
            "covered_lines": int(covered),
            "num_statements": 1,
            "missing_lines": int(not covered),
            "covered_branches": int(covered),
            "num_branches": 1,
            "missing_branches": int(not covered),
        },
    }


def test_coverage_cannot_omit_unexecuted_or_critical_functions(inventoried_package: Path) -> None:
    """An unexecuted critical function fails even with overall coverage above 95%."""
    coverage = inventoried_package / "coverage.json"
    files: dict[str, dict[str, object]] = {}
    for path, functions in inventory(inventoried_package).items():
        files[path] = _coverage_entry()
        if functions:
            files[path]["functions"] = {name: _coverage_entry() for name in functions}
    payload = {"meta": {"branch_coverage": True}, "files": files}
    _save(coverage, payload)
    evaluate_coverage(coverage, inventoried_package)
    app = "src/eda_studio/application.py"
    files[app]["functions"] = {
        name: _coverage_entry(covered=name != "run_benchmark")
        for name in CRITICAL_FUNCTIONS["application.py"]
    }
    _save(coverage, payload)
    with pytest.raises(ValueError, match="critical line coverage below 100%"):
        evaluate_coverage(coverage, inventoried_package)
    del files["src/eda_studio/server.py"]
    _save(coverage, payload)
    with pytest.raises(ValueError, match="Coverage inventory differs"):
        evaluate_coverage(coverage, inventoried_package)
