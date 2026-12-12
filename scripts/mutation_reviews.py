"""Validate residual risk separately from exclusions and raw mutation outcomes."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import cast

from mutation_dispositions import variant_evidence
from mutation_evidence import TOOL_VERSION, Mutation, candidate_files
from mutation_proofs import proof_digest
from verify_support import fingerprint, load_json, require_object

REGISTRY = "scripts/mutation-survivor-reviews.json"
PROOF = {
    "supported_domain",
    "observed_difference",
    "contract",
    "justification",
    "reproduction",
    "consequences",
    "follow_up",
    "reviewer",
    "owner_approval",
    "revalidation",
}


def proof_context(root: Path) -> dict[str, str]:
    """Bind all maintained proof inputs except the self-referential review file."""
    inputs = candidate_files(root)
    inputs.pop(REGISTRY, None)
    return {
        "python": "3.12.1",
        "mutmut": TOOL_VERSION,
        "lock_sha256": inputs["uv.lock"],
        "dependencies_sha256": fingerprint(json.dumps(inputs, sort_keys=True).encode()),
    }


def _validate_decision(entry: dict[str, object], name: str) -> None:
    """Require affirmative owner acceptance and prohibit critical invariant waivers."""
    if (
        entry.get("decision") != "owner-accepted-residual-risk"
        or entry.get("risk") not in ("P1", "P2")
        or entry.get("violates_critical_invariant") is not False
    ):
        raise ValueError(f"Unapproved or blocking survivor review: {name}")
    when = entry.get("date")
    if not isinstance(when, str) or date.fromisoformat(when).isoformat() != when:
        raise ValueError(f"Invalid review date: {name}")
    for field in PROOF:
        value = entry.get(field)
        if not isinstance(value, str) or value.strip().casefold() in {
            "",
            "pending",
            "unknown",
            "tbd",
            "unapproved",
            "none",
            "n/a",
        }:
            raise ValueError(f"Incomplete review {field}: {name}")


def reviewed_survivors(
    root: Path, outcomes: dict[str, Mutation], dispositions: set[str]
) -> set[str]:
    """Return only exact surviving approvals, checking killed history for conflicts too."""
    data = load_json(root / REGISTRY)
    rows = data.get("reviews")
    if (
        set(data) != {"schema", "reviews", "reviews_sha256"}
        or type(data["schema"]) is not int
        or data["schema"] != 2
        or not isinstance(rows, list)
        or data["reviews_sha256"] != proof_digest(cast(list[object], rows))
    ):
        raise ValueError("Invalid survivor review registry")
    context = proof_context(root)
    reviewed: set[str] = set()
    allowed: set[str] = set()
    for raw in cast(list[object], rows):
        entry = require_object(raw)
        name = entry.get("mutation")
        if (
            not isinstance(name, str)
            or name not in outcomes
            or name in reviewed
            or name in dispositions
        ):
            raise ValueError(f"Unknown, duplicate or conflicting survivor review: {name}")
        reviewed.add(name)
        mutation = outcomes[name]
        if mutation.exit_code not in (0, 1):
            raise ValueError(f"Unresolved reviewed mutation: {name}")
        expected = (
            context
            | variant_evidence(mutation)
            | {"source_sha256": fingerprint((root / mutation.source).read_bytes())}
        )
        fields = PROOF | {"mutation", "date", "risk", "decision", "violates_critical_invariant"}
        if set(entry) != fields | expected.keys() or any(
            entry[k] != v for k, v in expected.items()
        ):
            raise ValueError(f"Stale or malformed survivor review: {name}")
        _validate_decision(entry, name)
        if mutation.exit_code == 0:
            allowed.add(name)
    return allowed
