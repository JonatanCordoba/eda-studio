"""Require complete, clean findings reports before a scanner gate can pass."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from lock_audit import check_audit_report, export_audit_requirements
from verify import openapi, sarif_gate, zap_gate


def test_openapi_scan_scope_keeps_all_api_operations(tmp_path: Path) -> None:
    """Keep packaged browser resources out of API-specific findings."""
    destination = tmp_path / "scan" / "openapi.json"
    openapi(destination)
    spec = json.loads(destination.read_bytes())
    assert spec["servers"] == [{"url": "http://127.0.0.1:8765"}]
    assert {route: list(operations) for route, operations in spec["paths"].items()} == {
        "/api/health": ["get"],
        "/api/report": ["get"],
        "/api/analyze": ["post"],
        "/api/benchmark": ["post"],
    }
    request = spec["paths"]["/api/benchmark"]["post"]["requestBody"]
    example = request["content"]["application/json"]["example"]
    assert example["cv_splits"] == 2
    assert example["tree_estimators"] == 10
    assert example["filename"] == "synthetic.csv"


def test_sarif_gate_requires_codeql_inventory_and_no_findings(tmp_path: Path) -> None:
    """Only a nonempty CodeQL report with a results list can pass."""
    report = tmp_path / "python.sarif"
    with pytest.raises(ValueError, match="missing"):
        sarif_gate(tmp_path)
    run: dict[str, object] = {"tool": {"driver": {"name": "CodeQL"}}, "results": []}
    for record in (run, run | {"results": [{"ruleId": "test"}]}, {"tool": run["tool"]}):
        report.write_text(json.dumps({"version": "2.1.0", "runs": [record]}), encoding="utf-8")
        if record == run:
            sarif_gate(tmp_path)
        else:
            with pytest.raises(ValueError):
                sarif_gate(tmp_path)


def test_zap_gate_requires_report_for_the_configured_local_site(tmp_path: Path) -> None:
    """Require intact scanner and site identity, and reject any reported alert."""
    report = tmp_path / "zap.json"
    with pytest.raises(FileNotFoundError):
        zap_gate(report)
    report.write_text('{"site": [', encoding="utf-8")
    with pytest.raises(ValueError):
        zap_gate(report)

    site: dict[str, object] = {
        "@name": "http://127.0.0.1:8765",
        "@host": "127.0.0.1",
        "@port": "8765",
        "@ssl": "false",
        "alerts": [],
    }
    complete = {"@programName": "ZAP", "@version": "2.17.1", "site": [site]}
    report.write_text(json.dumps(complete), encoding="utf-8")
    zap_gate(report)

    cases = (
        (complete | {"@programName": "unknown"}, "scanner identity"),
        (complete | {"@version": ""}, "scanner identity"),
        (complete | {"site": []}, "site results"),
        (complete | {"site": [site, site]}, "site results"),
        (complete | {"site": [{"@name": site["@name"]}]}, "Unexpected site"),
        (complete | {"site": [site | {"@name": "http://127.0.0.1:8765/path"}]}, "Unexpected site"),
        (complete | {"site": [site | {"@name": "https://example.invalid"}]}, "Unexpected site"),
        (complete | {"site": [site | {"@host": "example.invalid"}]}, "Unexpected site"),
        (complete | {"site": [site | {"@port": "80"}]}, "Unexpected site"),
        (complete | {"site": [site | {"@ssl": "true"}]}, "Unexpected site"),
        (complete | {"site": [site | {"alerts": None}]}, "Missing ZAP alerts list"),
        (complete | {"site": [site | {"alerts": [{"risk": "0"}]}]}, "Unresolved ZAP alerts"),
    )
    for record, reason in cases:
        report.write_text(json.dumps(record), encoding="utf-8")
        with pytest.raises(ValueError, match=reason):
            zap_gate(report)


def test_audit_gate_checks_marker_variants_and_scanner_findings(tmp_path: Path) -> None:
    """Audit all locked versions, including distributions intended for other platforms."""
    lock = tmp_path / "uv.lock"
    digest = "a" * 64
    packages = """
requires-python = "==3.12.1"
[[package]]
name = "eda-studio"
version = "0.1.0"
source = { editable = "." }
[[package]]
name = "marker-package"
version = "1.2"
source = { registry = "https://pypi.org/simple" }
sdist = { hash = "sha256:DIGEST" }
""".replace("DIGEST", digest)
    lock.write_text(packages, encoding="utf-8")
    requirements = tmp_path / "audit.txt"
    export_audit_requirements(lock, requirements)
    assert f"marker-package==1.2 --hash=sha256:{digest}" in requirements.read_text()
    report = tmp_path / "sca.json"
    result: dict[str, object] = {"name": "marker-package", "version": "1.2", "vulns": []}
    report.write_text(json.dumps({"dependencies": [result]}), encoding="utf-8")
    check_audit_report(lock, report)
    for entries in (
        [],
        [result, result],
        [result | {"skip_reason": "unavailable"}],
        [result | {"vulns": [{"id": "TEST-0001"}]}],
    ):
        report.write_text(json.dumps({"dependencies": entries}), encoding="utf-8")
        with pytest.raises(ValueError):
            check_audit_report(lock, report)
