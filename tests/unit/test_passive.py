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


FIT = "Mean Fit Time (s)"
BENCHMARK = ORIGIN + "/api/benchmark"


def timing_alert(*digits: str) -> Record:
    """Build the actual passive timestamp alert shape without storing a capture."""
    return {
        **ALERT,
        "alertRef": "10096",
        "pluginid": "10096",
        "riskcode": "1",
        "confidence": "1",
        "riskdesc": "Low (Low)",
        "count": str(len(digits)),
        "instances": [
            OBSERVATION | {"method": "POST", "uri": BENCHMARK, "evidence": value}
            for value in digits
        ],
    }


def paired(scores: str, other: str | None = None) -> str:
    """Preserve numeric spellings and distinct benchmark metadata in the two views."""
    return (
        '{"status":"ok","report":{"benchmark":{"experiment_id":"synthetic","summary":{},'
        '"scores":'
        + scores
        + '},"recommendation":{"benchmark":{"summary":{},"scores":'
        + (scores if other is None else other)
        + "}}}}"
    )


def benchmark_fixture(root: Path, body: str, *alerts: Record) -> None:
    """Record the same response in both synthetic HARs for an offline review."""
    fixture(root, *alerts)
    for name in ("browser.har", "history.har"):
        path = root / name
        data = json.loads(path.read_bytes())
        for entry in data["log"]["entries"]:
            if entry["request"]["url"] == BENCHMARK:
                entry["response"]["content"]["text"] = body
        path.write_text(json.dumps(data))


@pytest.mark.parametrize("status", [0, 2])
def test_hosted_fit_times(tmp_path: Path, status: int) -> None:
    """Require both hosted fractions to resolve to their exact paired model rows."""
    scores = json.dumps(
        [
            {"Model": "LogisticRegression", FIT: 0.0048238277},
            {"Model": "DummyClassifier", FIT: 0.0062314034},
            {"Model": "HistGradientBoostingClassifier", FIT: 0.0331005573},
            {"Model": "RandomForestClassifier", FIT: 0.1901403427},
            {"Model": "ExtraTreesClassifier", FIT: 0.1492721081},
        ]
    )
    benchmark_fixture(tmp_path, paired(scores), timing_alert("1492721081", "1901403427"))
    assert review(tmp_path, status, NOW, NOW)
    results = json.loads((tmp_path / "review.json").read_bytes())["findings"]
    assert len(results) == 2
    for verdict, index in zip(results, (4, 3), strict=True):
        assert FIT in verdict and json.loads(scores)[index]["Model"] in verdict
        assert f"report.benchmark.scores[{index}]" in verdict
        assert f"report.recommendation.benchmark.scores[{index}]" in verdict


def test_variable_fit_time_follows_model_across_rows(tmp_path: Path) -> None:
    """A new measured value must bind to its own row without relying on a fixed index."""
    scores = '[{"Model":"DifferentClassifier","Mean Fit Time (s)":1.2816374509}]'
    benchmark_fixture(tmp_path, paired(scores), timing_alert("2816374509"))
    assert review(tmp_path, 2, NOW, NOW)
    result = json.loads((tmp_path / "review.json").read_bytes())["findings"][0]
    assert "DifferentClassifier" in result and "report.benchmark.scores[0]" in result


def test_false_positive_requires_metric_context(tmp_path: Path) -> None:
    """Restrict the two historical Std observations to the paired reviewed fractions."""
    scores = (
        '[{"Model":"LogisticRegression","Std F1 Macro":0.1643167673,'
        '"Std Roc Auc":0.1767766953,"Mean Fit Time (s)":0.01,"n":1}]'
    )
    benchmark_fixture(tmp_path, paired(scores), timing_alert("1643167673", "1767766953"))
    path = tmp_path / "passive.json"
    history = exchanges(tmp_path / "history.har")
    key = ("POST", BENCHMARK)
    a, b, c, body = history[key]
    results = findings(path, history, NOW, NOW)
    assert len(results) == 2
    assert "False positive" in results[0] and "Std F1 Macro" in results[0]
    assert "Std Roc Auc" in results[1]
    for changed in (
        body.replace('"n":1', '"n":1643167673', 1),
        body.replace("Std F1 Macro", "Std Recall"),
        body.replace("0.1767766953", "1.1767766953"),
        body.replace("LogisticRegression", "DifferentClassifier"),
        scores,
    ):
        history[key] = (a, b, c, changed)
        with pytest.raises(ValueError):
            findings(path, history, NOW, NOW)


DIGITS = "1492721081"
ROW = '{"Model":"ExtraTreesClassifier","Mean Fit Time (s)":0.1492721081}'
ROWS = "[" + ROW + "]"


@pytest.mark.parametrize(
    "extra",
    ['"timestamp":1492721081', '"other":0.1492721081', '"1492721081":0', '"note":"1492721081"'],
)
def test_no_unaccounted_occurrences(tmp_path: Path, extra: str) -> None:
    """Reject a third occurrence anywhere in the response despite a genuine pair."""
    body = paired(ROWS)[:-1] + "," + extra + "}"
    benchmark_fixture(tmp_path, body, timing_alert(DIGITS))
    with pytest.raises(ValueError, match="Unreviewed"):
        review(tmp_path, 0, NOW, NOW)


@pytest.mark.parametrize(
    "token",
    [
        '"0.1492721081"',
        "1492721081",
        "-0.1492721081",
        "0.14927210810",
        "0.1492721081e0",
        "null",
        "true",
        "false",
        "NaN",
        "Infinity",
        "-Infinity",
        "1e999",
    ],
)
def test_fit_time_must_be_exact_decimal(tmp_path: Path, token: str) -> None:
    """Reject nonnumbers, integers, malformed durations and lexical near matches."""
    body = paired(ROWS.replace("0.1492721081", token))
    benchmark_fixture(tmp_path, body, timing_alert(DIGITS))
    with pytest.raises(ValueError):
        review(tmp_path, 2, NOW, NOW)


def test_reject_invalid_or_ambiguous_score_pairs(tmp_path: Path) -> None:
    """Reject displaced evidence, hidden duplicates and malformed or inconsistent copies."""
    second = '{"Model":"Other","Mean Fit Time (s)":0.01}'
    ordered = f"[{ROW},{second}]"
    for body in (
        paired(ROWS) + "!",
        paired(ROWS).replace('"ok"', '"error"'),
        paired(ROWS).replace('"report":', '"report":{},"report":'),
        paired(ROWS).replace('"Model":', '"Model":"Other","Model":'),
        paired(ROWS).replace('"summary":{}', '"summary":{"n":1e999}'),
        paired(ROWS).replace('"summary":{}', '"summary":{"n":NaN}'),
        paired(ROWS).replace('"recommendation":', '"elsewhere":'),
        paired(ROW),
        paired(ROWS, "[]"),
        paired(ROWS, ROWS.replace("0.149", "1.149")),
        paired(ROWS, ROWS.replace("ExtraTreesClassifier", "Other")),
        paired(ordered, f"[{second},{ROW}]"),
        paired(ordered, ordered.replace("0.01", "0.010")),
        paired(ordered, ordered.replace("0.01", "true")),
        paired(ordered.replace("Other", "ExtraTreesClassifier")),
        paired(ROWS.replace('"ExtraTreesClassifier"', "null")),
        paired(ROWS.replace('"ExtraTreesClassifier"', '" "')),
        paired(ROWS.replace(FIT, "Mean Score Time (s)")),
        paired(ROWS.replace(FIT, "Std F1 Macro")),
        paired(ROWS.replace(FIT, "timestamp")),
        paired(ROWS.replace("0.1492721081", "0.1492721081492721081")),
    ):
        benchmark_fixture(tmp_path, body, timing_alert(DIGITS))
        with pytest.raises(ValueError):
            review(tmp_path, 2, NOW, NOW)


def test_timing_alert_rejects_metadata_and_evidence_drift(tmp_path: Path) -> None:
    """Preserve strict alert, endpoint, count, duplicate and evidence constraints."""
    base = timing_alert(DIGITS)
    instance = OBSERVATION | {"uri": BENCHMARK, "method": "POST", "evidence": DIGITS}
    for change in (
        {"pluginid": "other"},
        {"riskcode": "0"},
        {"confidence": "2"},
        {"systemic": True},
        {"riskdesc": "Low (Medium)"},
        {"count": "2"},
        {"alertRef": 10096},
        {"alertRef": "unknown"},
        {"count": "2", "instances": [instance, instance]},
    ):
        benchmark_fixture(tmp_path, paired(ROWS), base | change)
        with pytest.raises(ValueError):
            review(tmp_path, 0, NOW, NOW)
    for drift in (
        {"uri": ORIGIN + "/api/analyze"},
        {"method": "GET"},
        {"attack": "unexpected"},
        {"param": "Model"},
        {"evidence": 1492721081},
        {"evidence": "149272108"},
        {"evidence": "149272108\uff11"},
        {"evidence": "1492721081."},
    ):
        alert = base | {"instances": [instance | drift]}
        benchmark_fixture(tmp_path, paired(ROWS), alert)
        with pytest.raises(ValueError):
            review(tmp_path, 2, NOW, NOW)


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
    (tmp_path / "browser.har").unlink()
    with pytest.raises(FileNotFoundError):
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
