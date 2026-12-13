"""Capture campaign inputs and reconcile Mutmut 3.3.1's reports with its raw output."""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from typing import cast

from verify_support import file_hash, fingerprint, load_json, require_object

TOOL_VERSION = "3.3.1"
MUTANT_ID = re.compile(r"(?P<module>eda_studio(?:\.\w+)*)\.(?P<body>x[_ǁ]\w+)__mutmut_[1-9][0-9]*")
STATUS_BY_CODE: dict[int | None, str] = {
    0: "survived",
    1: "killed",
    2: "check was interrupted by user",
    3: "killed",  # Mutmut's label only. Pytest INTERNAL_ERROR cannot count as a kill.
    5: "no tests",
    33: "no tests",
    34: "skipped",
    35: "suspicious",
    36: "timeout",
    -24: "timeout",
    24: "timeout",
    152: "timeout",
    255: "timeout",
    -11: "segfault",
    None: "not checked",
}
INPUT_TREES = (".github", "scripts", "src/eda_studio", "tests", "typings")
ROOT_INPUTS = (
    ".gitignore",
    ".python-version",
    "LICENSE",
    "MIGRATION.md",
    "README.md",
    "conftest.py",
    "pyproject.toml",
    "setup.cfg",
    "setup.sh",
    "uv.lock",
)
CACHE_DIRS = {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}


@dataclass(frozen=True)
class Mutation:
    """Link one raw outcome to its source and exact generated function bodies."""

    source: str
    function: str
    original: str
    variant: str
    exit_code: int | None


def candidate_files(root: Path) -> dict[str, str]:
    """Hash source, resources, tests, verification configuration and dependency lock."""
    paths = {root / name for name in ROOT_INPUTS if (root / name).exists()}
    for name in INPUT_TREES:
        paths.update(
            path
            for path in (root / name).rglob("*")
            if not CACHE_DIRS.intersection(path.relative_to(root).parts)
            and (path.is_file() or path.is_symlink())
        )
    return {path.relative_to(root).as_posix(): file_hash(path) for path in sorted(paths)}


def package_module(source: str) -> str:
    """Translate a source path to the module identity used by Mutmut."""
    module = Path(source).relative_to("src").with_suffix("")
    return ".".join(module.parts).removesuffix(".__init__")


def _function_identity(body: str) -> str:
    """Decode Mutmut's function or class method trampoline name."""
    if body.startswith("x_"):
        return body[2:]
    prefix, class_name, method_name = body.split("ǁ")
    if prefix != "x" or not class_name or not method_name:
        raise ValueError(f"Invalid method identity: {body}")
    return f"{class_name}.{method_name}"


def _generated_functions(source: Path) -> dict[str, str]:
    """Extract exact original and mutant definitions from instrumented source."""
    text = source.read_text(encoding="utf-8")
    definitions: dict[str, str] = {}
    lines = text.splitlines(keepends=True)
    for node in ast.walk(ast.parse(text, filename=str(source))):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and "__mutmut_" in node.name:
            if node.end_lineno is None or node.name in definitions:
                raise ValueError(f"Duplicate or incomplete generated function: {node.name}")
            definitions[node.name] = "".join(lines[node.lineno - 1 : node.end_lineno])
    return definitions


def _require_metadata_inventory(workspace: Path, sources: set[str]) -> None:
    """Reject missing or additional Mutmut metadata files."""
    expected = {f"{source}.meta" for source in sources}
    actual = {path.relative_to(workspace).as_posix() for path in workspace.rglob("*.py.meta")}
    if actual != expected:
        raise ValueError(
            f"Metadata files differ: missing={sorted(expected - actual)}, "
            f"unexpected={sorted(actual - expected)}"
        )


def load_metadata(workspace: Path, sources: set[str]) -> tuple[dict[str, Mutation], dict[str, str]]:
    """Require metadata and instrumented definitions for every maintained Python module."""
    _require_metadata_inventory(workspace, sources)
    outcomes: dict[str, Mutation] = {}
    artifacts: dict[str, str] = {}
    for source in sorted(sources):
        generated = workspace / source
        metadata_path = generated.with_suffix(".py.meta")
        artifacts[source] = file_hash(generated)
        artifacts[f"{source}.meta"] = file_hash(metadata_path)
        metadata = load_json(metadata_path)
        if metadata.keys() != {"exit_code_by_key", "hash_by_function_name"}:
            raise ValueError(f"Invalid Mutmut metadata fields: {metadata_path}")
        if metadata["hash_by_function_name"] != {}:
            raise ValueError(f"Unexpected Mutmut 3.3.1 function hashes: {metadata_path}")
        raw = require_object(metadata["exit_code_by_key"])
        definitions = _generated_functions(generated)
        module = package_module(source)
        generated_ids = {
            f"{module}.{name}" for name in definitions if MUTANT_ID.fullmatch(f"{module}.{name}")
        }
        if generated_ids != raw.keys():
            raise ValueError(f"Generated and raw mutation inventories differ: {source}")
        for name, raw_code in raw.items():
            if name in outcomes or (raw_code is not None and type(raw_code) is not int):
                raise ValueError(f"Duplicate mutation ID or invalid raw exit code: {name}")
            if raw_code not in STATUS_BY_CODE:
                raise ValueError(f"Unrecognized raw exit code {raw_code}: {name}")
            body = name.rsplit(".", maxsplit=1)[1].rpartition("__mutmut_")[0]
            original = definitions.get(f"{body}__mutmut_orig")
            if original is None:
                raise ValueError(f"Missing generated original: {name}")
            outcomes[name] = Mutation(
                source,
                _function_identity(body),
                original,
                definitions[name.rsplit(".", maxsplit=1)[1]],
                raw_code,
            )
    if not outcomes:
        raise ValueError("Empty mutation inventory")
    return outcomes, artifacts


def load_report(path: Path, outcomes: dict[str, Mutation]) -> dict[str, str]:
    """Reject malformed, duplicate, missing or contradictory text report rows."""
    report: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        name, separator, label = line.strip().partition(": ")
        if not separator or name not in outcomes or name in report:
            raise ValueError(f"Invalid or duplicate mutation result: {line}")
        if label != STATUS_BY_CODE[outcomes[name].exit_code]:
            raise ValueError(f"Report status disagrees with raw metadata: {name}")
        report[name] = label
    if report.keys() != outcomes.keys():
        raise ValueError("Report and raw mutation inventories differ")
    return report


def verify_generated(root: Path, raw_hashes: dict[str, str], sources: set[str]) -> None:
    """Reproduce the complete generated inventory directly from pinned candidate source."""
    # This internal entry point is tied to the required 3.3.1 release.
    generator = cast(
        Callable[[str, str], tuple[str, Sequence[str]]],
        import_module("mutmut.file_mutation").mutate_file_contents,
    )
    for source in sorted(sources):
        original = (root / source).read_text(encoding="utf-8")
        generated, _ = generator(source, original)
        if fingerprint(generated.encode("utf-8")) != raw_hashes[source]:
            raise ValueError(f"Generated mutations differ from the candidate: {source}")


def inventory_hash(outcomes: dict[str, Mutation]) -> str:
    """Fingerprint sorted mutation IDs independently of report order and status."""
    return fingerprint("\n".join(sorted(outcomes)).encode("utf-8"))


def require_version() -> None:
    """Enforce the release whose generated code and raw statuses are understood."""
    if version("mutmut") != TOOL_VERSION:
        raise ValueError(f"Mutmut must be exactly {TOOL_VERSION}")
