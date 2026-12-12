"""Gate local SARIF findings and provide a synthetic OpenAPI DAST description."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import cast

from lock_audit import check_audit_report, export_audit_requirements
from verify_support import load_json, require_object
from zap_dispositions import approved_instances, approved_passive_instances
from zap_evidence import IMAGE, Stage, Surface, check_execution


def sarif_gate(directory: Path) -> None:
    """Require actual CodeQL SARIF 2.1.0 result sets free of findings."""
    files = sorted(directory.rglob("*.sarif"))
    if not files:
        raise ValueError("CodeQL SARIF report missing")
    for file in files:
        data = load_json(file)
        runs = data.get("runs")
        if data.get("version") != "2.1.0" or not isinstance(runs, list) or not runs:
            raise ValueError(f"Invalid or empty CodeQL SARIF report: {file}")
        for value in cast(list[object], runs):
            _check_codeql_run(require_object(value), file)


def _check_codeql_run(run: dict[str, object], path: Path) -> None:
    """Validate scanner identity, any reported invocation status and required results."""
    tool = require_object(require_object(run.get("tool")).get("driver"))
    if tool.get("name") != "CodeQL":
        raise ValueError(f"Unexpected SARIF tool: {path}")
    invocations = run.get("invocations", [])
    if not isinstance(invocations, list) or any(
        require_object(invocation).get("executionSuccessful") is not True
        for invocation in cast(list[object], invocations)
    ):
        raise ValueError(f"Unsuccessful CodeQL invocation: {path}")
    results = run.get("results")
    if not isinstance(results, list):
        raise ValueError(f"Missing CodeQL results: {path}")
    if results:
        raise ValueError(f"Unresolved CodeQL results: {path}")


def zap_gate(report: Path) -> None:
    """Check a ZAP result file identifies the authorized loopback site and has no alerts."""
    _, alerts = _zap_alerts(report)
    if alerts:
        raise ValueError("Unresolved ZAP alerts: http://127.0.0.1:8765")


def zap_active_gate(report: Path, image: str, registry: Path) -> None:
    """Record exact active decisions and reject any remaining alert, including informational."""
    version, alerts = _zap_alerts(report)
    cache = [item for item in alerts if require_object(item).get("alertRef") == "10049-1"]
    for approval, digest in approved_instances(version, image, cache, registry, stage="active"):
        print(f"Owner-reviewed active observation {approval}: {digest}")
    if len(cache) != len(alerts):
        raise ValueError(f"Unresolved active ZAP alerts: {len(alerts) - len(cache)}")


def zap_passive_gate(report: Path, image: str, registry: Path) -> None:
    """Enforce exact owner decisions on an identified passive report."""
    version, alerts = _zap_alerts(report)
    for approval, digest in approved_passive_instances(version, image, alerts, registry):
        print(f"Owner-reviewed passive observation {approval}: {digest}")


def zap_evidence_gate(
    report: Path,
    evidence: Path,
    *,
    candidate: str,
    run_id: str,
    stage: Stage,
    surface: Surface,
) -> None:
    """Require matching run context, positive coverage and independent findings review."""
    status = check_execution(
        evidence, report, candidate=candidate, run_id=run_id, stage=stage, surface=surface
    )
    print(f"Packaged scanner exit {status}")
    version, alerts = _zap_alerts(report)
    if version != "2.17.1":
        raise ValueError("Unexpected scanner version")
    if surface == "web":
        # The authorized no-store tuples apply only to the four JSON operations.
        zap_gate(report)
    elif stage == "active":
        zap_active_gate(report, IMAGE, Path(__file__).with_name("zap-active-dispositions.json"))
    else:
        zap_passive_gate(report, IMAGE, Path(__file__).with_name("zap-dispositions.json"))
    print("Independent findings assessment passed")
    if status == 1:
        raise ValueError("Scanner classified at least one finding as FAIL")
    if status == 2 and not alerts:
        raise ValueError("Warning status lacks matching findings")


def zap_evidence_bundle(directory: Path, candidate: str, run_id: str) -> None:
    """Assess all four archived reports, retaining a failure for any incomplete component."""
    failures: list[str] = []
    stages: tuple[Stage, ...] = ("passive", "active")
    surfaces: tuple[Surface, ...] = ("api", "web")
    for stage in stages:
        for surface in surfaces:
            key = f"{stage}-{surface}"
            print(f"Assessing {key}")
            try:
                zap_evidence_gate(
                    directory / f"{key}.json",
                    directory / f"{key}.evidence.json",
                    candidate=candidate,
                    run_id=run_id,
                    stage=stage,
                    surface=surface,
                )
            except (ValueError, OSError) as exc:
                failures.append(f"{key}: {exc}")
    if failures:
        raise ValueError("\n".join(failures))


def _zap_alerts(report: Path) -> tuple[str, list[object]]:
    """Require one report for the authorized loopback origin."""
    data = load_json(report)
    version = data.get("@version")
    sites = data.get("site")
    if (
        data.get("@programName") != "ZAP"
        or not isinstance(version, str)
        or not version.strip()
        or not isinstance(sites, list)
        or len(cast(list[object], sites)) != 1
    ):
        raise ValueError("Missing ZAP scanner identity or site results")
    (value,) = cast(list[object], sites)
    site = require_object(value)
    name = site.get("@name")
    if (
        name != "http://127.0.0.1:8765"
        or site.get("@host") != "127.0.0.1"
        or site.get("@port") != "8765"
        or site.get("@ssl") != "false"
    ):
        raise ValueError(f"Unexpected site in ZAP report: {name}")
    alerts = site.get("alerts")
    if not isinstance(alerts, list):
        raise ValueError("Missing ZAP alerts list")
    return version, cast(list[object], alerts)


def openapi(path: Path) -> None:
    """Describe only disposable local API endpoints for ZAP; use bounded synthetic examples."""
    payload = {
        "csv": "x,target\n1,0\n2,1\n3,0\n4,1\n5,0\n6,1\n7,0\n8,1\n",
        "target": "target",
        "task_type": "classification",
        "filename": "synthetic.csv",
        "cv_splits": 2,
        "tree_estimators": 10,
    }
    schema = {
        "type": "object",
        "required": ["csv", "target", "task_type"],
        "properties": {
            "csv": {"type": "string", "example": payload["csv"]},
            "target": {"type": "string", "example": "target"},
            "task_type": {"type": "string", "enum": ["classification", "regression"]},
            "filename": {"type": "string", "example": "synthetic.csv"},
            "cv_splits": {"type": "integer", "minimum": 2, "maximum": 2, "example": 2},
            "tree_estimators": {"type": "integer", "minimum": 10, "maximum": 10, "example": 10},
        },
    }
    response = {"200": {"description": "Success"}, "400": {"description": "Invalid request"}}
    paths: dict[str, object] = {
        route: {"get": {"responses": response}} for route in ("/api/health", "/api/report")
    }
    for route in ("/api/analyze", "/api/benchmark"):
        paths[route] = {
            "post": {
                "requestBody": {
                    "required": True,
                    "content": {"application/json": {"schema": schema, "example": payload}},
                },
                "responses": response,
            }
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "openapi": "3.0.3",
                "info": {"title": "EDA Studio local disposable scan", "version": "0.1.0"},
                "servers": [{"url": "http://127.0.0.1:8765"}],
                "paths": paths,
            }
        ),
        encoding="utf-8",
    )


def _active_image(image: str | None) -> str:
    """Require explicit scanner identity from the evidence producer or job environment."""
    if image is None:
        image = os.environ.get("ZAP_IMAGE")
    if not image:
        raise ValueError("Active report requires the executed scanner image")
    return image


def main() -> None:
    """Run the chosen evidence gate or create the scanner description."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "operation",
        choices=[
            "sarif",
            "openapi",
            "zap-report",
            "zap-passive-report",
            "zap-evidence",
            "audit-input",
            "audit-report",
        ],
    )
    parser.add_argument("path", type=Path)
    parser.add_argument("--lock", type=Path, default=Path("uv.lock"))
    parser.add_argument("--scanner-image")
    parser.add_argument("--candidate", default="")
    parser.add_argument("--run-id", default="")
    args = parser.parse_args()
    operation = cast(str, args.operation)
    path = cast(Path, args.path)
    lock = cast(Path, args.lock)
    try:
        match operation:
            case "sarif":
                sarif_gate(path)
            case "openapi":
                openapi(path)
            case "zap-evidence":
                zap_evidence_bundle(path, cast(str, args.candidate), cast(str, args.run_id))
            case "zap-report":
                image = _active_image(cast(str | None, args.scanner_image))
                zap_active_gate(
                    path, image, Path(__file__).with_name("zap-active-dispositions.json")
                )
            case "zap-passive-report":
                image = cast(str | None, args.scanner_image)
                if image is None:
                    raise ValueError("Passive report requires the executed scanner image")
                zap_passive_gate(path, image, Path(__file__).with_name("zap-dispositions.json"))
            case "audit-input":
                export_audit_requirements(lock, path)
            case "audit-report":
                check_audit_report(lock, path)
            case _:
                raise ValueError(f"Unknown verification operation: {operation}")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
