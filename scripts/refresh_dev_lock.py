"""Resolve approved dev dependencies without changing the locked runtime graph."""

from __future__ import annotations

import json
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

RuntimeSnapshot = dict[str, set[tuple[str, str]]]


def runtime_snapshot(lock: bytes) -> RuntimeSnapshot:
    """Collect every locked runtime version/source, including platform variants.

    Follow only ordinary dependency edges from the root project, not extras or
    dependency groups. Conservatively include every variant of each reachable
    package, so a change on a different supported platform is rejected too.
    """
    document = tomllib.loads(lock.decode("utf-8"))
    if document.get("requires-python") != "==3.12.1":
        raise ValueError("Expected the exact Python 3.12.1 lock constraint.")
    by_name: dict[str, list[dict[str, Any]]] = {}
    for entry in document["package"]:
        by_name.setdefault(entry["name"], []).append(entry)
    roots = by_name.get("eda-studio", [])
    if len(roots) != 1:
        raise ValueError("Expected exactly one eda-studio lock entry.")
    pending = [dependency["name"] for dependency in roots[0].get("dependencies", [])]
    snapshot: RuntimeSnapshot = {}
    while pending:
        name = pending.pop()
        if name in snapshot:
            continue
        entries = by_name.get(name)
        if not entries:
            raise ValueError(f"Missing runtime package entry: {name}")
        snapshot[name] = {
            (entry["version"], json.dumps(entry["source"], sort_keys=True)) for entry in entries
        }
        for entry in entries:
            pending.extend(dependency["name"] for dependency in entry.get("dependencies", []))
    return snapshot


def compare_runtime(before: RuntimeSnapshot, after: RuntimeSnapshot) -> None:
    """Fail closed if resolution adds, drops, or changes a runtime package."""
    changes = sorted(
        name for name in before.keys() | after.keys() if before.get(name) != after.get(name)
    )
    if changes:
        detail = "\n".join(
            f"  {name}: {sorted(before.get(name, set()))} -> {sorted(after.get(name, set()))}"
            for name in changes
        )
        raise ValueError(f"Resolution changed the locked runtime graph:\n{detail}")


def refresh(root: Path) -> None:
    """Resolve in place and restore the original lock on any failed gate."""
    executable = shutil.which("uv")
    if executable is None:
        raise SystemExit("uv is required on PATH.")
    lock = root / "uv.lock"
    original = lock.read_bytes()
    before = runtime_snapshot(original)
    expected = {"pandas": "2.3.3", "scipy": "1.18.1", "scikit-learn": "1.9.1"}
    for name, version in expected.items():
        if {item[0] for item in before.get(name, set())} != {version}:
            raise ValueError(
                f"The new type declarations target {name}=={version}; "
                "the current lock differs. Do not update until the mismatch is reviewed."
            )
    backup = root / ".uv.lock.patch03-backup"
    # Exclusive creation avoids replacing a backup from an interrupted refresh.
    with backup.open("xb") as handle:
        handle.write(original)
    success = False
    try:
        subprocess.run(  # noqa: S603 -- absolute trusted uv executable and fixed arguments
            [executable, "lock", "--python", "3.12.1", "--no-python-downloads"],
            cwd=root,
            check=True,
        )
        compare_runtime(before, runtime_snapshot(lock.read_bytes()))
        subprocess.run(  # noqa: S603 -- absolute trusted uv executable and fixed arguments
            [executable, "lock", "--check", "--python", "3.12.1", "--no-python-downloads"],
            cwd=root,
            check=True,
        )
        success = True
    finally:
        if not success:
            backup.replace(lock)
            print("Lock refresh failed; the original uv.lock was restored.")
        else:
            backup.unlink()
    print(f"Lock refreshed; all {len(before)} runtime package identities preserved.")


def main() -> None:
    """Run the guarded resolver from the repository containing this script."""
    refresh(Path(__file__).resolve().parents[1])


if __name__ == "__main__":
    main()
