"""Run Mutmut in a new staged candidate and record matching campaign evidence."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO, cast

from critical_inventory import inventory
from mutation_evidence import (
    MUTANT_ID,
    TOOL_VERSION,
    candidate_files,
    inventory_hash,
    load_metadata,
    load_report,
    require_version,
)
from mutation_gate import witnesses
from verify_support import file_hash, write_json

LIMITS = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "LOKY_MAX_CPU_COUNT": "1",
}


def _stage(root: Path, workspace: Path, candidate: dict[str, str]) -> None:
    """Copy exact maintained inputs to an independent workspace without a prior mutmut cache."""
    for relative in candidate:
        destination = workspace / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / relative, destination)
    if candidate_files(workspace) != candidate or candidate_files(root) != candidate:
        raise ValueError("Candidate inputs changed while staging")


def _run(
    workspace: Path, env: dict[str, str], log: BinaryIO, args: list[str], *, merge: bool = True
) -> int:
    """Run the locked Mutmut release in the staged candidate and preserve the exit code."""
    return subprocess.run(  # noqa: S603 -- current interpreter and validated Mutmut arguments
        [sys.executable, "-c", "from mutmut.__main__ import cli; cli()", *args],
        cwd=workspace,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT if merge else None,
        check=False,
    ).returncode


def run_campaign(directory: Path, workers: int, selectors: list[str]) -> Path:
    """Stage the candidate, execute a full or exact-ID run, and seal available artifacts."""
    require_version()
    if sys.version_info[:3] != (3, 12, 1):
        raise ValueError("Campaigns require Python 3.12.1")
    if workers < 1 or any(MUTANT_ID.fullmatch(name) is None for name in selectors):
        raise ValueError("Provide positive workers and exact, fully qualified mutation IDs")
    if len(set(selectors)) != len(selectors):
        raise ValueError("Duplicate targeted mutation IDs")

    root = Path.cwd()
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    workspace = directory / "workspace"
    (directory / "witnesses").mkdir()
    candidate = candidate_files(root)
    scope = inventory(root)
    _stage(root, workspace, candidate)
    run_args = ["run", "--max-children", str(workers), *selectors]
    result_args = ["results", "--all", "true"]
    write_json(
        directory / "start.json",
        {
            "schema": 1,
            "candidate": candidate,
            "mutmut": TOOL_VERSION,
            "python": "3.12.1",
            "scope": "targeted" if selectors else "full",
            "workers": workers,
            "selectors": selectors,
            "started_at": datetime.now(UTC).isoformat(),
            "run": run_args,
            "results": result_args,
            "thread_limits": LIMITS,
        },
    )

    env = os.environ.copy()
    env.pop("MUTANT_UNDER_TEST", None)
    env.pop("PYTEST_PLUGINS", None)
    env.update(LIMITS)
    env.update(
        PYTHONWARNINGS="error",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTEST_ADDOPTS="-p mutation_pytest",
        PYTHONPATH=str(workspace / "scripts"),
        EDA_MUTATION_WITNESSES=str(directory / "witnesses"),
    )
    with (directory / "run.log").open("xb") as log:
        run_code = _run(workspace, env, log, run_args)
    report = directory / "results.txt"
    with report.open("xb") as sink:
        results_code = _run(workspace, env, sink, result_args, merge=False)
    write_json(directory / "exit-codes.json", {"run": run_code, "results": results_code})
    if run_code or results_code:
        raise ValueError(f"Mutmut failed: run={run_code}, results={results_code}")

    if candidate_files(root) != candidate or candidate_files(workspace) != candidate:
        raise ValueError("Candidate changed during the campaign")
    mutations, raw = load_metadata(workspace / "mutants", set(scope))
    load_report(report, mutations)
    checked = {name for name, mutation in mutations.items() if mutation.exit_code is not None}
    if checked != (set(selectors) if selectors else mutations.keys()):
        raise ValueError("Incomplete campaign or unexpected selection")
    manifest = directory / "manifest.json"
    write_json(
        manifest,
        {
            "candidate": candidate,
            "start_sha256": file_hash(directory / "start.json"),
            "completed": True,
            "finished_at": datetime.now(UTC).isoformat(),
            "run_exit_code": run_code,
            "results_exit_code": results_code,
            "report_sha256": file_hash(report),
            "run_log_sha256": file_hash(directory / "run.log"),
            "inventory_sha256": inventory_hash(mutations),
            "raw_files": raw,
            "witnesses": witnesses(directory, mutations),
        },
    )
    return manifest


def main() -> None:
    """Run an isolated campaign from the current candidate root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--select", action="append", default=[])
    args = parser.parse_args()
    try:
        print(
            run_campaign(
                cast(Path, args.directory), cast(int, args.workers), cast(list[str], args.select)
            )
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
