"""Shared file identity and strict JSON decoding for local verification evidence."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from typing import cast


def fingerprint(content: bytes) -> str:
    """Return the SHA-256 fingerprint of exact artifact bytes."""
    return sha256(content).hexdigest()


def file_hash(path: Path) -> str:
    """Fingerprint a regular file without following an artifact symlink."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file: {path}")
    return fingerprint(path.read_bytes())


def require_object(value: object) -> dict[str, object]:
    """Validate a JSON object before consuming its fields."""
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    record = cast(dict[object, object], value)
    if any(not isinstance(key, str) for key in record):
        raise ValueError("Expected string JSON keys")
    return cast(dict[str, object], record)


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject duplicate JSON keys, even when their values agree."""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    """Reject nonstandard numeric values that JSON evidence cannot encode."""
    raise ValueError(f"Invalid JSON constant: {value}")


def load_json(path: Path) -> dict[str, object]:
    """Decode an evidence object and reject duplicate keys or nonfinite constants."""
    return require_object(
        json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_fields,
            parse_constant=_reject_constant,
        )
    )


def write_json(path: Path, value: object) -> None:
    """Create a versioned evidence record without clobbering an existing file."""
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
