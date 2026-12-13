"""Challenge the passive gate with fixtures, never treated as evidence of execution."""

import json
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from passive import SCOPE, SCRIPT, Record, exchanges, findings, review
from zap_evidence import ORIGIN

NOW = datetime(2026, 12, 12, tzinfo=UTC)
ALERT = {
    "alertRef": "10109",
    "pluginid": "10109",
    "riskcode": "0",
    "confidence": "2",
    "riskdesc": "Informational (Medium)",
    "systemic": False,
    "count": "1",
}
OBSERVATION = {"method": "GET", "uri": ORIGIN + "/", "attack": "", "param": "", "evidence": SCRIPT}


def fixture(root: Path, *alerts: Mapping[str, object]) -> None:
    """Create representative HAR and JSON inputs for a single offline verdict."""
    site = {
        "@name": ORIGIN,
        "@host": "127.0.0.1",
        "@port": "8765",
        "@ssl": "false",
        "alerts": alerts,
    }
    report = {
        "@programName": "ZAP",
        "@version": "2.17.1",
        "site": [site],
        "created": NOW.isoformat(),
    }
    (root / "passive.json").write_text(json.dumps(report))
    entries: list[Record] = []
    for (method, url), media in SCOPE.items():
        request: Record = {"method": method, "url": url, "headers": []}
        if method == "POST":
            request["postData"] = {"text": "{}"}
        mime = media + "; charset=utf-8"
        content = {"text": SCRIPT if media == "text/html" else "{}", "mimeType": mime}
        entries.append(
            {
                "request": request,
                "response": {
                    "status": 200,
                    "content": content,
                    "headers": [
                        {"name": "Content-Type", "value": mime},
                        {"name": "Cache-Control", "value": "no-store"},
                    ],
                },
            }
        )
    for name in ("browser.har", "history.har"):
        (root / name).write_text(json.dumps({"log": {"entries": entries}}))
    (root / "zap.log").write_text("[main ] INFO  CommandLine - Job report finished")
    (root / "scanner.log").write_text(
        "".join(
            f"Job {job} finished, time taken: 00:00:00\n"
            for job in ("import", "passiveScan-wait", "export", "report", "exitStatus")
        )
    )


@pytest.mark.parametrize("status", [0, 1, 2, 3, 124, -15, 7])
def test_exit_and_review_are_independent(tmp_path: Path, status: int) -> None:
    """Record exact classifications even for rejected exits and block every execution failure."""
    fixture(tmp_path, ALERT | {"instances": [OBSERVATION]})
    assert review(tmp_path, status, NOW, NOW) is (status in {0, 2})
    verdict = json.loads((tmp_path / "review.json").read_bytes())
    assert verdict["status"] == status and "10109" in verdict["findings"][0]


@pytest.mark.parametrize("status", [0, 2])
def test_clean_and_undocumented_warning(tmp_path: Path, status: int) -> None:
    """A clean report cannot explain a nonzero warning."""
    fixture(tmp_path)
    assert review(tmp_path, status, NOW, NOW) is (status == 0)


@pytest.mark.parametrize("status", [0, 1, 2])
def test_unknown_alert_or_changed_context(tmp_path: Path, status: int) -> None:
    """A zero exit must not bypass a changed rule, risk or instance."""
    known = ALERT | {"instances": [OBSERVATION]}
    for change in (
        {"riskcode": "3"},
        {"alertRef": "unknown"},
        {"instances": [OBSERVATION | {"uri": ORIGIN + "/app.js"}]},
    ):
        fixture(tmp_path, known | change)
        with pytest.raises(ValueError, match="Unreviewed"):
            review(tmp_path, status, NOW, NOW)


def test_exact_approved_warning(tmp_path: Path) -> None:
    """Match only the passive health no-store decision for this scanner."""
    instance = OBSERVATION | {
        "uri": ORIGIN + "/api/health",
        "evidence": "no-store",
        "otherinfo": "",
    }
    fixture(tmp_path, ALERT | {"alertRef": "10049-1", "pluginid": "10049", "instances": [instance]})
    assert review(tmp_path, 2, NOW, NOW)
    assert "D-07" in (tmp_path / "review.json").read_text()


def test_false_positive_requires_metric_context(tmp_path: Path) -> None:
    """An identical ten-digit field outside either reviewed fraction must block."""
    key = ("POST", ORIGIN + "/api/benchmark")
    item = OBSERVATION | {"method": key[0], "uri": key[1], "evidence": "1643167673"}
    fixture(
        tmp_path,
        ALERT
        | {
            "alertRef": "10096",
            "pluginid": "10096",
            "riskcode": "1",
            "confidence": "1",
            "riskdesc": "Low (Low)",
            "instances": [item],
        },
    )
    path = tmp_path / "passive.json"
    history = exchanges(tmp_path / "history.har")
    a, b, c, _ = history[key]
    body = '[{"Std F1 Macro": 0.1643167673, "n": 1}, {"Std F1 Macro": 0.1643167673, "n": 2}]'
    history[key] = (a, b, c, body)
    assert "False positive" in findings(path, history, NOW, NOW)[0]
    history[key] = (a, b, c, body.replace('"n": 1', '"n": 1643167673'))
    with pytest.raises(ValueError, match="Unreviewed"):
        findings(path, history, NOW, NOW)


def test_invalid_stale_or_missing_report(tmp_path: Path) -> None:
    """Bind the report to this ZAP release, run window and loopback origin."""
    fixture(tmp_path)
    path = tmp_path / "passive.json"
    original = path.read_text()
    with pytest.raises(ValueError, match="Stale"):
        review(tmp_path, 0, NOW + timedelta(seconds=1), NOW + timedelta(seconds=2))
    for invalid in (original.replace("2.17.1", "2.17.0"), original.replace("8765", "8000"), "{"):
        path.write_text(invalid)
        with pytest.raises(ValueError):
            review(tmp_path, 0, NOW, NOW)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        review(tmp_path, 0, NOW, NOW)


def test_history_must_match_complete_traffic(tmp_path: Path) -> None:
    """Reject absent, altered, wrong-origin or unsuccessful traffic and incomplete jobs."""
    fixture(tmp_path)
    path = tmp_path / "history.har"
    data = json.loads(path.read_bytes())
    data["log"]["entries"].pop()
    original = path.read_text()
    for changed in (
        json.dumps(data),
        original.replace("8765", "8000"),
        original.replace("200", "503"),
        original.replace("app.js", "other.js", 1),
    ):
        path.write_text(changed)
        with pytest.raises(ValueError):
            review(tmp_path, 0, NOW, NOW)
    fixture(tmp_path)
    (tmp_path / "scanner.log").write_text("")
    assert not review(tmp_path, 0, NOW, NOW)


def test_scanner_diagnostic_blocks_even_with_reviewed_alert(tmp_path: Path) -> None:
    """Retain a separate failure for a scanner problem during a reviewed warning."""
    fixture(tmp_path, ALERT | {"instances": [OBSERVATION]})
    (tmp_path / "zap.log").write_text("[main ] WARN  Passive scanner unavailable")
    assert not review(tmp_path, 2, NOW, NOW)
    assert json.loads((tmp_path / "review.json").read_bytes())["unexpected_diagnostics"] == 1
