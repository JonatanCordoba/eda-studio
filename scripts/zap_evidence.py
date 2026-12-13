"""Validate archived packaged-scan evidence independently of scanner execution."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal, cast

from verify_support import file_hash, load_json, require_object

Stage = Literal["passive", "active"]
Surface = Literal["api", "web"]
IMAGE = "ghcr.io/zaproxy/zaproxy@sha256:d0fa70b1d435b883ed66ab97f8b50a5406dc75e9fbaeef80a8884293c8f9437c"
ORIGIN = "http://127.0.0.1:8765"
REQUIRED = {
    "api": {
        ("GET", "/api/health"): "application/json",
        ("GET", "/api/report"): "application/json",
        ("POST", "/api/analyze"): "application/json",
        ("POST", "/api/benchmark"): "application/json",
    },
    "web": {
        ("GET", "/"): "text/html",
        ("GET", "/app.js"): "text/javascript",
        ("GET", "/styles.css"): "text/css",
    },
}


def _coverage(surface: Surface, observations: object) -> None:
    """Check independent successful response evidence for each required operation."""
    if not isinstance(observations, list):
        raise ValueError("Missing coverage evidence")
    remaining = REQUIRED[surface].copy()
    for raw in cast(list[object], observations):
        item = require_object(raw)
        method, path = item.get("method"), item.get("path")
        if not isinstance(method, str) or not isinstance(path, str):
            raise ValueError("Malformed coverage identity")
        media = remaining.pop((method, path), None)
        if (
            media is None
            or item.get("media_type") != media
            or type(item.get("status")) is not int
            or item["status"] != 200
        ):
            raise ValueError("Unexpected, duplicate or unsuccessful coverage evidence")
    if remaining:
        raise ValueError("Incomplete coverage evidence")


def check_execution(
    evidence: Path,
    report: Path,
    *,
    candidate: str,
    run_id: str,
    stage: Stage,
    surface: Surface,
) -> int:
    """Bind the trusted producer's status and coverage to one report and expected run."""
    file_hash(evidence)
    record = load_json(evidence)
    if (
        stage not in ("active", "passive")
        or surface not in REQUIRED
        or not re.fullmatch("[0-9a-f]{40}", candidate)
        or not run_id.strip()
    ):
        raise ValueError("Invalid expected evidence identity")
    expected = {
        "candidate": candidate,
        "run_id": run_id,
        "stage": stage,
        "surface": surface,
        "target": ORIGIN,
        "image": IMAGE,
        "version": "2.17.1",
        "report_sha256": file_hash(report),
    }
    if any(record.get(k) != v for k, v in expected.items()) or record.get("completed") is not True:
        raise ValueError("Incomplete or mismatched execution evidence")
    status = record.get("exit_code")
    if type(status) is not int or status not in (0, 1, 2):
        raise ValueError("Scanner execution failed or was interrupted")
    _coverage(surface, record.get("coverage"))
    return status
