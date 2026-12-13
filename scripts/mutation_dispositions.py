"""Validate owner-approved equivalent or invalid mutation dispositions."""

from __future__ import annotations

from datetime import date
from difflib import unified_diff
from pathlib import Path
from typing import cast

from mutation_evidence import TOOL_VERSION, Mutation
from mutation_proofs import validate_proofs
from verify_support import file_hash, fingerprint, load_json, require_object

PROOF_FIELDS = (
    "reason",
    "supported_domain",
    "dependencies",
    "reproduction",
    "reviewer",
    "owner_approval",
)


def variant_evidence(mutation: Mutation) -> dict[str, str]:
    """Derive exact fingerprints and a normalized, reproducible function diff."""
    before = mutation.original.splitlines(keepends=True)
    after = mutation.variant.splitlines(keepends=True)
    # Mutmut gives function variants distinct names. Align the declarations to expose body changes.
    after[0] = after[0].replace(after[0].partition("(")[0], before[0].partition("(")[0], 1)
    diff = "".join(unified_diff(before, after, fromfile=mutation.source, tofile=mutation.source))
    return {
        "source": mutation.source,
        "function": mutation.function,
        "original_sha256": fingerprint(mutation.original.encode("utf-8")),
        "variant_sha256": fingerprint(mutation.variant.encode("utf-8")),
        "diff": diff,
    }


def _validate_entry(record: dict[str, object], mutation: Mutation, name: str) -> str:
    """Check approval, proof, review date and the exact mutation variant."""
    if record.get("state") != "owner-approved":
        raise ValueError(f"No owner-approved disposition: {name}")
    disposition = record.get("disposition")
    if disposition not in ("equivalent", "invalid"):
        raise ValueError(f"Invalid disposition: {name}")
    if mutation.exit_code not in (0, 1) and disposition != "invalid":
        raise ValueError(f"An unresolved mutation requires evidenced invalidity: {name}")
    for field in PROOF_FIELDS:
        proof = record.get(field)
        if not isinstance(proof, str) or not proof.strip():
            raise ValueError(f"Missing disposition evidence {field}: {name}")
    review_date = record.get("date")
    if (
        not isinstance(review_date, str)
        or date.fromisoformat(review_date).isoformat() != review_date
    ):
        raise ValueError(f"Invalid ISO review date: {name}")
    for field, evidence in variant_evidence(mutation).items():
        if record.get(field) != evidence:
            raise ValueError(f"Stale or mismatched disposition {field}: {name}")
    return cast(str, disposition)


def approved_exclusions(
    path: Path | None,
    outcomes: dict[str, Mutation],
    lock_hash: str,
    root: Path = Path("."),
    *,
    registered: set[str] | None = None,
) -> dict[str, str]:
    """Validate every supplied exclusion before changing any score denominator."""
    if path is None:
        raise ValueError("Missing disposition registry")
    data = load_json(path)
    if (
        type(data.get("schema")) is not int
        or data.get("schema") != 2
        or data.get("mutmut") != TOOL_VERSION
    ):
        raise ValueError("Unknown disposition schema or mutation tool version")
    if data.get("lock_sha256") != lock_hash:
        raise ValueError("Disposition lock identity differs")
    records = data.get("exclusions")
    if not isinstance(records, list):
        raise ValueError("Expected a list of dispositions")
    validate_proofs(root, data, cast(list[object], records))
    exclusions: dict[str, str] = {}
    seen: set[str] = set()
    for raw in cast(list[object], records):
        record = require_object(raw)
        name = record.get("mutation")
        if not isinstance(name, str) or name in seen or name not in outcomes:
            raise ValueError(f"Invalid, duplicate or stale disposition ID: {name}")
        seen.add(name)
        mutation = outcomes[name]
        disposition = _validate_entry(record, mutation, name)
        if record.get("source_sha256") != file_hash(root / mutation.source):
            raise ValueError(f"Stale disposition source file: {name}")
        if mutation.exit_code != 1:
            exclusions[name] = disposition
    if registered is not None:
        registered.update(seen)
    return exclusions
