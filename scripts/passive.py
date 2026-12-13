"""Run pinned offline ZAP on browser traffic and independently review the result."""

from __future__ import annotations

import base64
import json
import math
import os
import re
import shutil
import subprocess
import sys
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from dashboard_smoke import smoke
from verify import zap_alerts
from verify_support import file_hash, load_json, require_object, write_json
from zap_dispositions import approved_passive_instances
from zap_evidence import IMAGE, ORIGIN, REQUIRED

HERE = Path(__file__).resolve().parent
SCOPE = {
    (method, ORIGIN + path): media
    for surface in REQUIRED.values()
    for (method, path), media in surface.items()
}
type Record = dict[str, object]
type Headers = list[tuple[str, str]]
type Exchanges = dict[tuple[str, str], tuple[Headers, str, Headers, str]]
SCRIPT = '<script src="/app.js"></script>'
METRICS = {"1643167673": "Std F1 Macro", "1767766953": "Std Roc Auc"}


def records(value: object) -> list[Record]:
    """Reject missing or structurally incomplete lists in scanner evidence."""
    if not isinstance(value, list):
        raise ValueError("Missing list")
    return [require_object(item) for item in cast(list[object], value)]


def headers(message: Record) -> Headers:
    """Keep all header values including duplicates when comparing the two captures."""
    return sorted((str(h["name"]).lower(), str(h["value"])) for h in records(message["headers"]))


def exchanges(path: Path) -> Exchanges:
    """Require exactly the seven successful, typed exchanges with embedded response bodies."""
    result: Exchanges = {}
    for item in records(require_object(load_json(path)["log"])["entries"]):
        request, response = require_object(item["request"]), require_object(item["response"])
        key = (str(request["method"]), str(request["url"]))
        content = require_object(response["content"])
        media = SCOPE.get(key)
        body = content.get("text")
        if (
            not media
            or key in result
            or response["status"] != 200
            or content["mimeType"] != media + "; charset=utf-8"
            or not isinstance(body, str)
            or not body
            or content.get("encoding") not in (None, "base64")
        ):
            raise ValueError("Unexpected passive scope or response")
        if content.get("encoding") == "base64":
            body = base64.b64decode(body, validate=True).decode()
        sent = require_object(request.get("postData", {})).get("text", "")
        received = headers(response)
        if (
            not isinstance(sent, str)
            or bool(sent) != (key[0] == "POST")
            or ("content-type", content["mimeType"]) not in received
            or ("cache-control", "no-store") not in received
        ):
            raise ValueError("Incomplete recorded exchange")
        result[key] = headers(request), sent, received, body
    if result.keys() != SCOPE.keys():
        raise ValueError("Missing passive scope")
    return result


@dataclass(frozen=True)
class _Number:
    """Retain JSON number tokens verbatim, distinct from strings and booleans."""

    token: str

    def __post_init__(self) -> None:
        """Reject NaN, infinities and numeric overflow anywhere in the response."""
        if not math.isfinite(float(self.token)):
            raise ValueError("Nonfinite benchmark number")


def _unique_object(pairs: list[tuple[str, object]]) -> Record:
    """Reject ambiguous JSON names before looking up either score table."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate benchmark key")
    return result


def _paired_scores(body: str) -> list[Record]:
    """Compare ordered score tables independently of their enclosing metadata."""
    payload = require_object(
        json.loads(
            body,
            object_pairs_hook=_unique_object,
            parse_int=_Number,
            parse_float=_Number,
            parse_constant=_Number,
        )
    )
    if payload.get("status") != "ok":
        raise ValueError("Expected successful benchmark response")
    report = require_object(payload.get("report"))
    recommendation = require_object(report.get("recommendation"))
    scores = records(require_object(report.get("benchmark")).get("scores"))
    copy = records(require_object(recommendation.get("benchmark")).get("scores"))
    if not scores or scores != copy:
        raise ValueError("Missing or inconsistent benchmark scores")
    models: set[str] = set()
    for row in scores:
        model = row.get("Model")
        if not isinstance(model, str) or not model.strip() or model in models:
            raise ValueError("Ambiguous benchmark model")
        models.add(model)
        if any(
            key != "Model" and value is not None and not isinstance(value, _Number)
            for key, value in row.items()
        ):
            raise ValueError("Unexpected score type")
        duration = row.get("Mean Fit Time (s)")
        if "Mean Fit Time (s)" in row and (
            not isinstance(duration, _Number) or duration.token.startswith("-")
        ):
            raise ValueError("Invalid fit duration")
    return scores


def _score_fraction(body: str, evidence: str) -> str:
    """Prove both literal matches are the entire fractional part of one paired value."""
    if not re.fullmatch(r"[0-9]{10}", evidence):
        raise ValueError("Invalid timestamp evidence")
    # Advance by one to include overlaps. Count keys, strings and unrelated numbers too.
    first = body.find(evidence)
    second = body.find(evidence, first + 1)
    if second < 0 or body.find(evidence, second + 1) >= 0:
        raise ValueError("Unreviewed passive instance")
    field = METRICS.get(evidence, "Mean Fit Time (s)")
    for index, row in enumerate(_paired_scores(body)):
        number = row.get(field)
        if not isinstance(number, _Number):
            continue
        if evidence in METRICS:
            if number.token != "0." + evidence or row["Model"] != "LogisticRegression":
                continue
        elif number.token.partition(".")[2] != evidence or "e" in number.token.lower():
            continue
        # Exact token equality in both rows accounts for the two raw matches above.
        return (
            f"False positive: {field} for {row['Model']} at report.benchmark.scores[{index}] "
            f"and report.recommendation.benchmark.scores[{index}]"
        )
    raise ValueError("Unreviewed passive instance")


def classify(rule: str, item: Record, history: Exchanges) -> str:
    """Limit reviewed observations to their actual synthetic response context."""
    key = str(item["method"]), str(item["uri"])
    evidence = item.get("evidence")
    if not isinstance(evidence, str) or key not in history:
        raise ValueError("Unexpected finding context")
    body = history[key][-1]
    if item.get("param") != "" or item.get("attack") != "":
        raise ValueError("Unexpected finding context")
    if (
        rule == "10109"
        and key == ("GET", ORIGIN + "/")
        and evidence == SCRIPT
        and body.count(SCRIPT) == 1
    ):
        return "Informational: local dashboard loads its own app.js"
    if rule == "10096" and key == ("POST", ORIGIN + "/api/benchmark"):
        return _score_fraction(body, evidence)
    raise ValueError("Unreviewed passive instance")


def findings(path: Path, history: Exchanges, start: datetime, end: datetime) -> list[str]:
    """Review even successful and findings-related exits against exact report identity."""
    version, alerts = zap_alerts(path)
    data = load_json(path)
    created = datetime.fromisoformat(str(data["created"]))
    if version != "2.17.1" or not start <= created <= end:
        raise ValueError("Stale report or unexpected scanner")
    verdicts: list[str] = []
    cache: list[object] = []
    seen: set[tuple[str, str]] = set()
    for raw in alerts:
        alert = require_object(raw)
        rule = alert.get("alertRef")
        if not isinstance(rule, str):
            raise ValueError("Unreviewed passive finding")
        if rule == "10049-1":
            cache.append(alert)
            continue
        expected = {"10109": ("0", "2", "Informational (Medium)"), "10096": ("1", "1", "Low (Low)")}
        instances = records(alert["instances"])
        if (
            rule not in expected
            or alert["pluginid"] != rule
            or alert["systemic"] is not False
            or (alert["riskcode"], alert["confidence"], alert["riskdesc"]) != expected[rule]
            or not instances
            or alert["count"] != str(len(instances))
        ):
            raise ValueError("Unreviewed passive finding")
        for item in instances:
            identity = (rule, str(item["evidence"]))
            if identity in seen:
                raise ValueError("Duplicate finding")
            seen.add(identity)
            verdicts.append(f"{identity}: {classify(rule, item, history)}")
    for approval, digest in approved_passive_instances(
        version, IMAGE, cache, HERE / "zap-dispositions.json"
    ):
        verdicts.append(f"{approval} exact passive no-store {digest}")
    return verdicts


def review(root: Path, status: int, start: datetime, end: datetime) -> bool:
    """Record independent classifications before enforcing execution and completion."""
    history = exchanges(root / "history.har")
    if exchanges(root / "browser.har") != history:
        raise ValueError("Scanner did not observe the recorded traffic")
    reviewed = findings(root / "passive.json", history, start, end)
    output = (root / "scanner.log").read_text()
    complete = all(
        f"Job {job} finished, time taken:" in output
        for job in ("import", "passiveScan-wait", "export", "report", "exitStatus")
    )
    # With no network device Netty generates an internal identifier. No messages are sent.
    log = (root / "zap.log").read_text()
    unexpected = [
        line
        for line in log.splitlines()
        if re.search(r"\] (WARN|ERROR|FATAL) ", line)
        and not re.fullmatch(
            r".*\] WARN +MacAddressUtil - Failed to find a usable hardware "
            r"address from the network interfaces; using random bytes: "
            r"(?:[0-9a-f]{2}:){7}[0-9a-f]{2}",
            line,
        )
    ]
    accepted = (
        complete
        and bool(log.strip())
        and not unexpected
        and (status == 0 or (status == 2 and bool(reviewed)))
    )
    write_json(
        root / "review.json",
        {
            "status": status,
            "complete": complete,
            "unexpected_diagnostics": len(unexpected),
            "findings": reviewed,
            "scope": sorted(history),
            "accepted": accepted,
        },
    )
    return accepted


def revision() -> tuple[str, str]:
    """Identify HEAD and the effective index tree, rejecting unstaged or unexpected edits."""

    def git(*args: str) -> str:
        """Read the checked-out candidate without updating any reference."""
        return subprocess.check_output(["git", *args], text=True).strip()  # noqa: S603, S607

    git("diff", "--exit-code", "--quiet")
    commit, tree = git("rev-parse", "HEAD", "HEAD^{tree}").splitlines()
    index = git("write-tree")
    if git("ls-files", "--others", "--exclude-standard") or (
        "GITHUB_SHA" in os.environ and (os.environ["GITHUB_SHA"] != commit or index != tree)
    ):
        raise ValueError("Unexpected candidate checkout")
    return commit, index


def run(root: Path) -> None:
    """Create fresh run-owned artifacts, close the CLI, then analyze with no network."""
    candidate = revision()
    root.mkdir(parents=True)
    work = root / "offline"
    work.mkdir()
    work.chmod(0o770)
    plan = work / "passive.yaml"
    har = work / "browser.har"
    shutil.copyfile(HERE / plan.name, plan)
    smoke(Path(sys.executable).with_name("eda-studio"), har, explicit=True)
    exchanges(har)
    for path in (plan, har):
        path.chmod(0o640)
    inputs = {p.name: file_hash(p) for p in (plan, har)}
    name = "eda-passive-" + uuid.uuid4().hex
    command = [
        "timeout",
        "--kill-after=15",
        "360",
        "docker",
        "run",
        "--rm",
        "--name",
        name,
        "--network",
        "none",
        "--hostname",
        "localhost",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--cpus",
        "2",
        "--memory",
        "2g",
        "--pids-limit",
        "256",
        "--group-add",
        str(os.getgid()),
        "-v",
        f"{work.resolve()}:/zap/wrk:rw",
        IMAGE,
        "sh",
        "-c",
        "zap.sh -Xmx1g -silent -cmd -autorun /zap/wrk/passive.yaml; rc=$?; "
        'cp "$HOME/.ZAP/zap.log" /zap/wrk/zap.log || exit 3; exit "$rc"',
    ]
    start = datetime.now(UTC)
    with (work / "scanner.log").open("xb") as out, (work / "scanner.err").open("xb") as err:
        status = subprocess.run(command, stdout=out, stderr=err, check=False).returncode  # noqa: S603
    end = datetime.now(UTC)
    print("ZAP exit", status)
    if status in (124, 137):
        subprocess.run(["docker", "rm", "-f", name], check=False)  # noqa: S603, S607
    hashes = {p.name: file_hash(p) for p in work.iterdir()}
    write_json(
        root / "run.json",
        {
            "head": candidate[0],
            "tree": candidate[1],
            "run": name,
            "command": command,
            "start": start.isoformat(),
            "end": end.isoformat(),
            "exit": status,
            "sha256": hashes,
        },
    )
    try:
        passed = review(work, status, start, end)
    except (ValueError, KeyError, TypeError, OSError) as error:
        write_json(work / "review.json", {"status": status, "accepted": False, "error": str(error)})
        raise
    if not passed or not inputs.items() <= hashes.items() or revision() != candidate:
        raise ValueError("Passive verification failed")
    print((work / "review.json").read_text())


if __name__ == "__main__":
    run(Path(sys.argv[1]))
