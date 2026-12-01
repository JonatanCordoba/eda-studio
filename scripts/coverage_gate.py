"""Enforce independent line and branch coverage over the reviewed production inventory."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

from critical_inventory import inventory
from verify_support import load_json, require_object


def _counts(entry: dict[str, object], measure: str) -> tuple[int, int]:
    """Validate exact counts against the corresponding executed and missing entries."""
    summary = require_object(entry.get("summary"))
    suffix = "lines" if measure == "line" else "branches"
    count = summary.get(f"covered_{suffix}")
    total = summary.get("num_statements" if measure == "line" else "num_branches")
    executed = entry.get(f"executed_{suffix}")
    missing = entry.get(f"missing_{suffix}")
    if (
        type(count) is not int
        or type(total) is not int
        or not isinstance(executed, list)
        or not isinstance(missing, list)
        or count < 0
        or summary.get(f"missing_{suffix}") != len(cast(list[object], missing))
        or count + len(cast(list[object], missing)) != total
        or (measure == "branch" and len(cast(list[object], executed)) != count)
        or len(cast(list[object], executed)) < count
    ):
        raise ValueError(f"Invalid {measure} counts")
    return count, total


def _coverage_files(report: dict[str, object], root: Path) -> dict[str, dict[str, object]]:
    """Resolve each Coverage.py filename to a unique, exact path inside the candidate."""
    files: dict[str, dict[str, object]] = {}
    for name, record in require_object(report.get("files")).items():
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Coverage path is outside the candidate: {name}")
        relative = path.relative_to(root).as_posix()
        if relative in files:
            raise ValueError(f"Duplicate coverage path: {name}")
        entry = require_object(record)
        if entry.get("excluded_lines") != []:
            raise ValueError(f"Excluded production lines: {name}")
        files[relative] = entry
    return files


def _critical_entries(
    files: dict[str, dict[str, object]], scope: dict[str, frozenset[str] | None]
) -> list[dict[str, object]]:
    """Resolve whole-file and function-level coverage entries from shared inventory."""
    critical: list[dict[str, object]] = []
    for path, functions in scope.items():
        entry = files[path]
        if functions is None:
            critical.append(entry)
        elif functions:
            coverage_functions = require_object(entry.get("functions"))
            for name in sorted(functions):
                function = require_object(coverage_functions.get(name))
                if _counts(function, "line")[1] == 0:
                    raise ValueError(f"Empty critical coverage scope: {path}:{name}")
                critical.append(function)

    return critical


def evaluate(report_path: Path, root: Path = Path(".")) -> None:
    """Validate the report's complete production inventory and exact score thresholds."""
    root = root.resolve()
    report = load_json(report_path)
    if require_object(report.get("meta")).get("branch_coverage") is not True:
        raise ValueError("Missing branch coverage")
    files = _coverage_files(report, root)
    scope = inventory(root)
    if files.keys() != scope.keys():
        raise ValueError(
            f"Coverage inventory differs: missing={sorted(scope.keys() - files.keys())}, "
            f"unexpected={sorted(files.keys() - scope.keys())}"
        )

    failures: list[str] = []
    for label, entries, minimum in (
        ("overall", list(files.values()), 95),
        ("critical", _critical_entries(files, scope), 100),
    ):
        for measure in ("line", "branch"):
            counts = [_counts(entry, measure) for entry in entries]
            covered = sum(n for n, _ in counts)
            total = sum(n for _, n in counts)
            if not total:
                raise ValueError(f"No {label} {measure} coverage data")
            print(f"{label} {measure}: {covered}/{total} ({100 * covered / total:.4f}%)")
            if covered * 100 < minimum * total:
                failures.append(f"{label} {measure} coverage below {minimum}%")
    if failures:
        raise ValueError("; ".join(failures))


def main() -> None:
    """Evaluate coverage from the current candidate or an explicit candidate root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", default=Path("coverage.json"), nargs="?", type=Path)
    parser.add_argument("--root", default=Path("."), type=Path)
    args = parser.parse_args()
    try:
        evaluate(cast(Path, args.report), cast(Path, args.root))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
