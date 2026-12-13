"""Canonical ownership of critical invariants in the maintained Python package."""

from __future__ import annotations

import ast
from pathlib import Path

SOURCE = Path("src/eda_studio")

# Whole-file entries include module-level configuration, decorators and class setup.
CRITICAL_MODULES = {
    "cli.py": "Explicit operation, semantic options, local host and report destination",
    "config.py": "Packaged resources, limits, output locations and reproducibility defaults",
    "contracts.py": "Shared structured analytical results and serialization",
    "data/schema.py": "Semantic validation, target and feature eligibility, dataset identity",
    "data/sources.py": "Canonical CSV ingestion and structural validation",
    "diagnostics/associations.py": "Association statistics, support, direction and MI",
    "diagnostics/distributions.py": "Distribution calculations and undefined results",
    "diagnostics/profiling.py": "Data quality and descriptive statistics",
    "diagnostics/strategies.py": "Diagnostic scope, pair budgets, eligibility and status",
    "modeling/benchmarking.py": "Comparable folds, explicit fitting and result integrity",
    "modeling/estimators.py": "Baseline candidates, reproducible seeds and resource settings",
    "modeling/metrics.py": "Metric selection, sign, aggregation and undefined results",
    "modeling/preprocessing.py": "Fold-local transforms and semantic encodings",
    "modeling/recommendations.py": "Evidence-based decisions and benchmark compatibility",
    "modeling/validation.py": "Group, time and train/evaluation isolation",
    "reporting/builders.py": "Report provenance and structured evidence",
    "reporting/storage.py": "Strict JSON, matching artifact identity and atomic replacement",
    "server.py": "HTTP framing, input validation, isolation, privacy and subprocess lifecycle",
}
CRITICAL_FUNCTIONS = {
    "application.py": {
        "diagnose_and_recommend": "Orchestrate diagnostics without fitting",
        "build_analysis_report": "Validate inputs and associate report with matching benchmark",
        "run_benchmark": "Explicit execution, group and feature selection, identity and persistence",
        "_report_features": "Exclude target and prevent invalid or contradictory semantic roles",
        "_unique_report_columns": "Reject ambiguous duplicate feature selections",
        "_score_records": "Serialize benchmark values and preserve undefined results",
    },
}
GENERAL_FUNCTIONS = {"application.py": {"print_report"}}
PACKAGE_MARKERS = {
    "__init__.py",
    "data/__init__.py",
    "diagnostics/__init__.py",
    "modeling/__init__.py",
    "reporting/__init__.py",
}


def _functions(path: Path) -> set[str]:
    """Identify top-level functions and methods in a selectively classified module."""
    tree = ast.parse(path.read_bytes(), filename=str(path))
    functions: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            functions.add(node.name)
        if isinstance(node, ast.ClassDef):
            functions.update(
                f"{node.name}.{member.name}"
                for member in node.body
                if isinstance(member, ast.FunctionDef | ast.AsyncFunctionDef)
            )
    return functions


def inventory(root: Path) -> dict[str, frozenset[str] | None]:
    """Return source paths and critical functions, using None to cover an entire file."""
    package = root / SOURCE
    actual = {path.relative_to(package).as_posix() for path in package.rglob("*.py")}
    expected = CRITICAL_MODULES.keys() | CRITICAL_FUNCTIONS.keys() | PACKAGE_MARKERS
    if actual != expected:
        raise ValueError(
            f"Production inventory differs: unclassified={sorted(actual - expected)}, "
            f"missing={sorted(expected - actual)}"
        )
    result: dict[str, frozenset[str] | None] = {}
    for name in sorted(actual):
        path = (SOURCE / name).as_posix()
        if name in CRITICAL_MODULES:
            result[path] = None
            continue
        critical = frozenset(CRITICAL_FUNCTIONS.get(name, {}))
        general = GENERAL_FUNCTIONS.get(name, set())
        if _functions(root / path) != set(critical) | general or critical & general:
            raise ValueError(f"Function inventory differs: {path}")
        if name in PACKAGE_MARKERS:
            body = ast.parse((root / path).read_bytes()).body
            if any(
                not isinstance(node, ast.Import | ast.ImportFrom)
                and not (
                    isinstance(node, ast.Expr)
                    and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)
                )
                and not (
                    isinstance(node, ast.Assign)
                    and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id in {"__all__", "__version__"}
                )
                for node in body
            ):
                raise ValueError(f"Review non-declarative package marker: {path}")
        result[path] = critical
    return result
