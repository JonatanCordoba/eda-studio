"""Export and verify security audit inputs across the entire resolved lock."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import cast

from verify_support import load_json, require_object

PACKAGE = re.compile(r"[a-z0-9][a-z0-9-]*")
VERSION = re.compile(r"[a-zA-Z0-9.!+_-]+")
HASH = re.compile(r"sha256:[a-f0-9]{64}")


def _locked_packages(lock: Path) -> dict[tuple[str, str], set[str]]:
    """Read every public locked package version and its exact distribution hashes."""
    data = require_object(tomllib.loads(lock.read_text(encoding="utf-8")))
    entries = data.get("package")
    if not isinstance(entries, list) or data.get("requires-python") != "==3.12.1":
        raise ValueError("Missing exact Python or package inventory in uv.lock")
    packages: dict[tuple[str, str], set[str]] = {}
    roots = 0
    for value in cast(list[object], entries):
        entry = require_object(value)
        name, version = entry.get("name"), entry.get("version")
        if not isinstance(name, str) or not isinstance(version, str):
            raise ValueError("Missing lock package name or version")
        if PACKAGE.fullmatch(name) is None or VERSION.fullmatch(version) is None:
            raise ValueError(f"Invalid locked package identity: {name}")
        source = require_object(entry.get("source"))
        if name == "eda-studio" and source == {"editable": "."}:
            roots += 1
            continue
        if source != {"registry": "https://pypi.org/simple"}:
            raise ValueError(f"Review audit coverage for non-PyPI dependency: {name}")
        packages.setdefault((name, version), set()).update(_hashes(entry, name))
    if not packages or roots != 1:
        raise ValueError("Invalid root project or empty audit inventory")
    return packages


def _hashes(entry: dict[str, object], name: str) -> set[str]:
    """Require integrity hashes for every locked public distribution."""
    wheels = entry.get("wheels", [])
    if not isinstance(wheels, list):
        raise ValueError(f"Invalid wheel records: {name}")
    distributions = list(cast(list[object], wheels))
    if "sdist" in entry:
        distributions.append(entry["sdist"])
    hashes: set[str] = set()
    for distribution in distributions:
        digest = require_object(distribution).get("hash")
        if not isinstance(digest, str) or HASH.fullmatch(digest) is None:
            raise ValueError(f"Missing distribution hash: {name}")
        hashes.add(digest)
    if not hashes:
        raise ValueError(f"No locked distributions: {name}")
    return hashes


def export_audit_requirements(lock: Path, destination: Path) -> None:
    """Export all marker variants as audit queries, retaining the lock's hashes."""
    with destination.open("x", encoding="utf-8") as handle:
        handle.write("# Security audit input only. Use uv export for environment installation.\n")
        for (name, version), hashes in sorted(_locked_packages(lock).items()):
            options = " ".join(f"--hash={digest}" for digest in sorted(hashes))
            handle.write(f"{name}=={version} {options}\n")


def check_audit_report(lock: Path, report: Path) -> None:
    """Reject missing dependency records, skipped checks and reported advisories."""
    data = load_json(report)
    entries = data.get("dependencies")
    if not isinstance(entries, list):
        raise ValueError("Missing pip-audit dependency results")
    actual: set[tuple[str, str]] = set()
    findings: list[str] = []
    for value in cast(list[object], entries):
        item = require_object(value)
        name, version = item.get("name"), item.get("version")
        if not isinstance(name, str) or not isinstance(version, str):
            raise ValueError(f"Incomplete dependency audit result: {name}")
        identity = (name, version)
        vulns = item.get("vulns")
        if identity in actual or "skip_reason" in item or not isinstance(vulns, list):
            raise ValueError(f"Duplicate, skipped, or malformed audit result: {identity}")
        actual.add(identity)
        for vulnerability in cast(list[object], vulns):
            finding = require_object(vulnerability).get("id")
            if not isinstance(finding, str) or not finding.strip():
                raise ValueError(f"Audit finding lacks an ID: {identity}")
            findings.append(f"{name}=={version}: {finding}")
    expected = _locked_packages(lock).keys()
    if actual != expected:
        raise ValueError(
            f"Audit inventory differs: missing={sorted(expected - actual)}, "
            f"unexpected={sorted(actual - expected)}"
        )
    print(f"Dependency audit reports {len(actual)} locked versions and {len(findings)} findings.")
    if findings:
        raise ValueError("\n".join(findings))
