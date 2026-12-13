"""Resolve maintained proof inputs independently of the reviewing workstation."""

from __future__ import annotations

import json
import re
import sys
import sysconfig
from importlib.metadata import distribution
from pathlib import Path, PurePosixPath

from mutation_evidence import TOOL_VERSION, candidate_files, require_version
from verify_support import file_hash, fingerprint, require_object

PACKAGES = {"numpy": "numpy", "pandas": "pandas", "sklearn": "scikit-learn"}


def proof_digest(value: object) -> str:
    """Seal the complete ordered decision set, including historical references."""
    return fingerprint(json.dumps(value, sort_keys=True, allow_nan=False).encode())


def maintained_inputs(root: Path) -> dict[str, str]:
    """Exclude the two dependent registries from the equivalence input identity."""
    files = candidate_files(root)
    files.pop("scripts/mutation-dispositions.json", None)
    files.pop("scripts/mutation-survivor-reviews.json", None)
    return files


def _installed_file(scope: str, relative: str) -> Path:
    """Select a file in the current interpreter or the locked distribution."""
    if scope == "stdlib":
        base = Path(sysconfig.get_path("stdlib"))
    elif scope == "package" and relative.split("/")[0] in PACKAGES:
        package = distribution(PACKAGES[relative.split("/")[0]])
        base = Path(str(package.locate_file("")))
    else:
        raise ValueError(f"Unknown proof input scope: {scope}")
    path = base / relative
    if not path.resolve().is_relative_to(base.resolve()):
        raise ValueError(f"Proof escapes its installation: {relative}")
    return path


def validate_proofs(root: Path, data: dict[str, object], records: list[object]) -> None:
    """Verify runtime, current files and historical provenance without replaying archives."""
    require_version()
    if sys.version_info[:3] != (3, 12, 1) or data.get("python") != "3.12.1":
        raise ValueError("Disposition proofs require Python 3.12.1")
    inputs = maintained_inputs(root)
    if (
        data.get("mutmut") != TOOL_VERSION
        or data.get("lock_sha256") != inputs["uv.lock"]
        or data.get("maintained_sha256") != proof_digest(inputs)
    ):
        raise ValueError("Stale maintained proof context")
    evidence = require_object(data.get("proof_inputs"))
    if not evidence or not records:
        raise ValueError("Missing disposition decisions or proof inputs")
    _verify_dependencies(inputs, evidence)
    for raw in records:
        record = require_object(raw)
        refs = require_object(record.get("proof_dependency_fingerprints"))
        if refs.get("repo/" + str(record.get("source"))) != record.get("source_sha256") or any(
            key not in evidence or evidence[key] != value for key, value in refs.items()
        ):
            raise ValueError("Missing or contradictory disposition proof dependency")
    if data.get("proof_sha256") != proof_digest([evidence, records]):
        raise ValueError("Disposition evidence differs from the reviewed inventory")


def _verify_dependencies(inputs: dict[str, str], evidence: dict[str, object]) -> None:
    """Check every active proof byte against its portable identity."""
    for identity, digest in evidence.items():
        scope, _, relative = identity.partition("/")
        path = PurePosixPath(relative)
        if (
            not relative
            or path.is_absolute()
            or ".." in path.parts
            or path.as_posix() != relative
            or "\\" in relative
            or not isinstance(digest, str)
            or not re.fullmatch("[0-9a-f]{64}", digest)
        ):
            raise ValueError(f"Malformed proof dependency: {identity}")
        if scope == "archive":
            # These files document the original review. Their exact hashes are
            # sealed below, but a current proof cannot resolve against an archive.
            continue
        actual = (
            inputs.get(relative) if scope == "repo" else file_hash(_installed_file(scope, relative))
        )
        if actual != digest:
            raise ValueError(f"Stale proof dependency: {identity}")
