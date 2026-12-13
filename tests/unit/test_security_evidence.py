"""Require complete, clean findings reports before a scanner gate can pass."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from lock_audit import check_audit_report, export_audit_requirements
from verify import (
    openapi,
    sarif_gate,
    zap_active_gate,
    zap_evidence_bundle,
    zap_evidence_gate,
    zap_gate,
    zap_passive_gate,
)
from verify_support import file_hash
from zap_evidence import REQUIRED, Stage, Surface

ZAP_REGISTRY = Path(__file__).resolve().parents[2] / "scripts" / "zap-dispositions.json"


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


def test_passive_zap_gate_uses_only_exact_owner_approved_instances(tmp_path: Path) -> None:
    """Keep the four reviewed JSON routes and fail closed on report or scanner drift."""
    registry = json.loads(ZAP_REGISTRY.read_bytes())
    image = registry["image"]
    approved = [
        entry["instance"] | {"attack": "", "otherinfo": ""} for entry in registry["instances"]
    ]
    assert {item["uri"].rsplit("/", 1)[-1] for item in approved} == {
        "health",
        "report",
        "analyze",
        "benchmark",
    }
    alert: dict[str, object] = {
        "alertRef": "10049-1",
        "pluginid": "10049",
        "riskcode": "0",
        "confidence": "2",
        "riskdesc": "Informational (Medium)",
        "systemic": False,
        "count": "4",
        "instances": approved,
    }
    report = tmp_path / "passive.json"

    def write_report(observation: dict[str, object], version: str = "2.17.1") -> None:
        """Write a loopback report containing the chosen test observation."""
        report.write_text(
            json.dumps(
                {
                    "@programName": "ZAP",
                    "@version": version,
                    "site": [
                        {
                            "@name": "http://127.0.0.1:8765",
                            "@host": "127.0.0.1",
                            "@port": "8765",
                            "@ssl": "false",
                            "alerts": [observation],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    write_report(alert)
    zap_passive_gate(report, image, ZAP_REGISTRY)
    active = ZAP_REGISTRY.with_name("zap-active-dispositions.json")
    zap_active_gate(report, image, active)
    changed = tmp_path / "modified-decisions.json"
    for state in ("owner-approved", "rejected"):
        db = json.loads(active.read_bytes())
        db["instances"].append(db["instances"][0] | {"state": state})
        changed.write_text(json.dumps(db), encoding="utf-8")
        with pytest.raises(ValueError, match="duplicate active ZAP approval"):
            zap_active_gate(report, image, changed)
    with pytest.raises(ValueError, match="scanner identity differs"):
        zap_active_gate(report, image, ZAP_REGISTRY)
    with pytest.raises(ValueError, match="scanner identity differs"):
        zap_passive_gate(report, image, active)
    with pytest.raises(ValueError, match="scanner identity differs"):
        zap_active_gate(report, image + "0", active)
    mixed = json.loads(report.read_bytes())
    mixed["site"][0]["alerts"].append({"alertRef": "100000-1", "riskcode": "0"})
    report.write_text(json.dumps(mixed), encoding="utf-8")
    with pytest.raises(ValueError, match="Unresolved active ZAP alerts: 1"):
        zap_active_gate(report, image, active)
    write_report(alert)
    with pytest.raises(ValueError, match="Unresolved ZAP alerts"):
        zap_gate(report)
    with pytest.raises(ValueError, match="scanner identity differs"):
        zap_passive_gate(report, image + "0", ZAP_REGISTRY)
    write_report(alert, "2.17.2")
    with pytest.raises(ValueError, match="scanner identity differs"):
        zap_passive_gate(report, image, ZAP_REGISTRY)
    with pytest.raises(ValueError, match="scanner identity differs"):
        zap_active_gate(report, image, active)
    invalid_reports: tuple[dict[str, object], ...] = (
        {"riskcode": "1"},
        {"count": "5"},
        {"alertRef": "10096"},
        {"systemic": True},
        {"instances": []},
        {"instances": [approved[0]] * 4},
        {"instances": [approved[0] | {"uri": "http://127.0.0.1:8765/"}, *approved[1:]]},
        {"instances": [approved[0] | {"attack": "unexpected"}, *approved[1:]]},
        {"instances": [approved[0] | {"evidence": "no-cache"}, *approved[1:]]},
        {"instances": [approved[0] | {"method": "POST"}, *approved[1:]]},
    )
    for override in invalid_reports:
        write_report(alert | override)
        with pytest.raises(ValueError, match="active ZAP"):
            zap_active_gate(report, image, active)
        with pytest.raises(ValueError, match="passive ZAP"):
            zap_passive_gate(report, image, ZAP_REGISTRY)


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


@pytest.mark.parametrize("stage", ["active", "passive"])
@pytest.mark.parametrize("surface", ["api", "web"])
def test_packaged_report_policy(tmp_path: Path, stage: Stage, surface: Surface) -> None:
    """Exercise the offline gate using synthetic evidence, never a live scan."""
    report = tmp_path / "synthetic.json"
    evidence = tmp_path / "evidence.json"
    candidate = "a" * 40
    operation = {
        "api": [
            ("GET", "/api/health", "application/json"),
            ("GET", "/api/report", "application/json"),
            ("POST", "/api/analyze", "application/json"),
            ("POST", "/api/benchmark", "application/json"),
        ],
        "web": [
            ("GET", "/", "text/html"),
            ("GET", "/app.js", "text/javascript"),
            ("GET", "/styles.css", "text/css"),
        ],
    }
    coverage = [
        {"method": method, "path": path, "media_type": media, "status": 200}
        for method, path, media in operation[surface]
    ]
    site: dict[str, object] = {
        "@name": "http://127.0.0.1:8765",
        "@host": "127.0.0.1",
        "@port": "8765",
        "@ssl": "false",
        "alerts": [],
    }
    clean = {"@programName": "ZAP", "@version": "2.17.1", "site": [site]}
    report.write_text(json.dumps(clean), encoding="utf-8")
    original: dict[str, object] = {
        "candidate": candidate,
        "run_id": "synthetic-1",
        "stage": stage,
        "surface": surface,
        "target": site["@name"],
        "image": json.loads(ZAP_REGISTRY.read_bytes())["image"],
        "version": "2.17.1",
        "exit_code": 0,
        "completed": True,
        "coverage": coverage,
        "report_sha256": file_hash(report),
    }

    def check() -> None:
        """Pass independently expected run values into the maintained validation function."""
        zap_evidence_gate(
            report,
            evidence,
            candidate=candidate,
            run_id="synthetic-1",
            stage=stage,
            surface=surface,
        )

    with pytest.raises(ValueError, match="regular file"):
        check()
    evidence.write_text(json.dumps(original), encoding="utf-8")
    check()
    for status in (1, 2, 3, -9, 124, 125, 137, 143, 255, None, False, "0"):
        evidence.write_text(json.dumps(original | {"exit_code": status}), encoding="utf-8")
        with pytest.raises(ValueError):
            check()
    for key in original:
        incomplete = original.copy()
        del incomplete[key]
        evidence.write_text(json.dumps(incomplete), encoding="utf-8")
        with pytest.raises(ValueError):
            check()
    for change in (
        {"candidate": "b" * 40},
        {"run_id": "previous"},
        {"completed": False},
        {"stage": "other"},
        {"surface": "other"},
        {"target": "http://localhost:8765"},
        {"version": "2.17.2"},
        {"image": "unpinned"},
        {"report_sha256": "0" * 64},
        {"coverage": coverage[:-1]},
        {"coverage": coverage + coverage},
        {"coverage": [coverage[0] | {"status": 503}, *coverage[1:]]},
        {"coverage": [coverage[0] | {"media_type": "text/plain"}, *coverage[1:]]},
    ):
        evidence.write_text(json.dumps(original | change), encoding="utf-8")
        with pytest.raises(ValueError):
            check()
    for bad in ("{", "{}", json.dumps(clean | {"@version": "2.17.2"})):
        report.write_text(bad, encoding="utf-8")
        evidence.write_text(json.dumps(original | {"report_sha256": file_hash(report)}))
        with pytest.raises(ValueError):
            check()
    report.unlink()
    with pytest.raises(ValueError, match="regular file"):
        check()


def test_packaged_warning_requires_exact_review(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An independently approved warning may pass but cannot override a FAIL status."""
    report = tmp_path / "synthetic.json"
    evidence = tmp_path / "execution.json"
    registry = json.loads(ZAP_REGISTRY.with_name("zap-active-dispositions.json").read_bytes())
    instances = [r["instance"] | {"attack": "", "otherinfo": ""} for r in registry["instances"]]
    alert = {
        "alertRef": "10049-1",
        "pluginid": "10049",
        "riskcode": "0",
        "confidence": "2",
        "riskdesc": "Informational (Medium)",
        "systemic": False,
        "count": "4",
        "instances": instances,
    }
    site = {
        "@name": "http://127.0.0.1:8765",
        "@host": "127.0.0.1",
        "@port": "8765",
        "@ssl": "false",
    }
    coverage = [
        {"method": method, "path": path, "media_type": "application/json", "status": 200}
        for method, path in (
            ("GET", "/api/health"),
            ("GET", "/api/report"),
            ("POST", "/api/analyze"),
            ("POST", "/api/benchmark"),
        )
    ]

    def assess(exit_code: int, alerts: list[object]) -> None:
        """Bind each synthetic finding set to its own report bytes."""
        record = {"@programName": "ZAP", "@version": "2.17.1", "site": [site | {"alerts": alerts}]}
        report.write_text(json.dumps(record), encoding="utf-8")
        evidence.write_text(
            json.dumps(
                {
                    "report_sha256": file_hash(report),
                    "exit_code": exit_code,
                    "coverage": coverage,
                    "candidate": "a" * 40,
                    "run_id": "fixture",
                    "stage": "active",
                    "surface": "api",
                    "completed": True,
                    "image": registry["image"],
                    "version": "2.17.1",
                    "target": site["@name"],
                }
            ),
            encoding="utf-8",
        )
        zap_evidence_gate(
            report, evidence, candidate="a" * 40, run_id="fixture", stage="active", surface="api"
        )

    assess(2, [alert])
    assert capsys.readouterr().out.count("Owner-reviewed active observation") == 4
    with pytest.raises(ValueError, match="FAIL"):
        assess(1, [alert])
    assert "Independent findings assessment passed" in capsys.readouterr().out
    for status in (0, 1, 2):
        with pytest.raises(ValueError, match="Unresolved active"):
            assess(status, [alert, {"alertRef": "100000-1"}])
    with pytest.raises(ValueError, match="duplicate"):
        assess(2, [alert, alert])
    for changed in (instances[0] | {"method": "POST"}, instances[0] | {"param": "other"}):
        with pytest.raises(ValueError, match="Unresolved"):
            assess(2, [alert | {"instances": [changed, *instances[1:]]}])


def test_archived_evidence_requires_both_surfaces_and_stages(tmp_path: Path) -> None:
    """Reject incomplete archived bundles even where the other synthetic reports are clean."""
    site: dict[str, object] = {
        "@name": "http://127.0.0.1:8765",
        "@host": "127.0.0.1",
        "@port": "8765",
        "@ssl": "false",
        "alerts": [],
    }
    clean = {"@programName": "ZAP", "@version": "2.17.1", "site": [site]}
    image = json.loads(ZAP_REGISTRY.read_bytes())["image"]
    for stage in ("active", "passive"):
        for surface, required in REQUIRED.items():
            key = f"{stage}-{surface}"
            report = tmp_path / f"{key}.json"
            report.write_text(json.dumps(clean), encoding="utf-8")
            coverage = [
                {"method": method, "path": path, "status": 200, "media_type": media}
                for (method, path), media in required.items()
            ]
            record = {
                "stage": stage,
                "surface": surface,
                "report_sha256": file_hash(report),
                "version": "2.17.1",
                "image": image,
                "target": site["@name"],
                "completed": True,
                "candidate": "a" * 40,
                "run_id": "fixture",
                "coverage": coverage,
                "exit_code": 0,
            }
            (tmp_path / f"{key}.evidence.json").write_text(json.dumps(record), encoding="utf-8")
    zap_evidence_bundle(tmp_path, "a" * 40, "fixture")
    (tmp_path / "passive-api.json").unlink()
    (tmp_path / "active-web.evidence.json").unlink()
    with pytest.raises(ValueError, match="(?s)passive-api.*active-web"):
        zap_evidence_bundle(tmp_path, "a" * 40, "fixture")
