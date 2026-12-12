"""Verify HTTP rejection, worker failures and report isolation over loopback."""

from __future__ import annotations

import json
import runpy
import socket
import subprocess
import sys
import warnings
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from email.utils import parsedate_to_datetime
from http.client import HTTPConnection, HTTPMessage
from http.server import ThreadingHTTPServer
from io import BytesIO, StringIO, TextIOWrapper
from pathlib import Path
from threading import Event, Thread
from typing import Any, TextIO

import pandas as pd
import pytest

from eda_studio import server as dashboard
from eda_studio.data.schema import dataframe_signature, typed_dataframe_signature
from eda_studio.reporting.storage import benchmark_experiment_id, decode_json


@pytest.fixture
def endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[int]:
    """Start an isolated real HTTP listener with private artifact paths."""
    parent_dispatch = ThreadingHTTPServer.process_request

    def dispatch(
        listener: ThreadingHTTPServer, connection: socket.socket, address: tuple[str, int]
    ) -> None:
        """Verify socket handoff on the accept thread before starting a real worker."""
        # A broken handoff must close the accepted connection through the server's
        # normal error path. Sending invalid arguments to a daemon thread instead
        # can generate an unrelated pytest teardown failure.
        assert isinstance(connection, socket.socket)
        assert connection.getpeername() == address
        parent_dispatch(listener, connection, address)

    monkeypatch.setattr(ThreadingHTTPServer, "process_request", dispatch)
    server = dashboard.DashboardHTTPServer(
        ("127.0.0.1", 0),
        dashboard.make_handler(tmp_path / "report.json", tmp_path / "benchmark.json"),
    )
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        yield server.server_port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def request(
    port: int,
    method: str,
    path: str,
    body: str | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, bytes]:
    """Read a complete response from the isolated loopback endpoint."""
    connection = HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.request(method, path, body=body, headers=headers or {})
        # The HTTP/1.0 handler can finish sending the body before releasing its
        # operation slot. Wait for this connection to close before sequential calls.
        assert connection.sock is not None
        with connection.sock.dup() as completion:
            response = connection.getresponse()
            payload = response.read()
            assert completion.recv(1) == b""
            return response.status, payload
    finally:
        connection.close()


def upload() -> dict[str, Any]:
    """Supply a small valid classification dataset for request validation."""
    return {
        "csv": "x,target\n1,0\n2,1\n3,0\n4,1\n5,0\n6,1\n",
        "target": "target",
        "task_type": "classification",
        "cv_splits": 2,
        "tree_estimators": 10,
    }


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ([], "The request body must be a JSON object."),
        ({"csv": ""}, "CSV content is empty."),
        ({"target": 42}, "target and task_type must be strings."),
        ({"target": " "}, "Enter the target column name before analysing the CSV."),
        ({"target": "absent"}, "Target 'absent' not found. Available columns: ['x', 'target']"),
        (
            {"categorical_features": "x"},
            "categorical_features must be a list of non-empty column names.",
        ),
        (
            {"excluded_features": [42]},
            "excluded_features must be a list of non-empty column names.",
        ),
        ({"task_type": "not-a-task"}, "task_type must be 'classification' or 'regression'."),
    ],
)
def test_invalid_upload_is_rejected(
    endpoint: int, tmp_path: Path, payload: list[object] | dict[str, object], message: str
) -> None:
    """Reject untrusted malformed JSON fields before writing an artifact."""
    value = {**upload(), **payload} if isinstance(payload, dict) else payload
    status, body = request(
        endpoint, "POST", "/api/analyze", json.dumps(value), {"Content-Type": "application/json"}
    )
    assert status == 400
    assert json.loads(body) == {"error": message}
    assert not (tmp_path / "report.json").exists()
    assert not (tmp_path / "benchmark.json").exists()


@pytest.mark.parametrize(
    "host", ["user@localhost", "localhost:bad", "localhost:1", "localhost/path"]
)
def test_malformed_local_authority(endpoint: int, host: str) -> None:
    """Reject malformed authorities and wrong-port requests even on loopback."""
    status, _ = request(endpoint, "GET", "/api/health", headers={"Host": host})
    assert status == 403


def test_http_transport_and_assets(
    endpoint: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify bounded input, absent report and asset delivery through the transport."""
    headers = {"Content-Type": "application/json"}
    status, body = request(endpoint, "GET", "/api/health")
    assert status == 200 and json.loads(body) == {"status": "ok"}
    status, body = request(endpoint, "POST", "/api/analyze", "", headers)
    assert status == 400 and json.loads(body) == {"error": "Request body is empty."}
    assert request(endpoint, "POST", "/api/analyze", "{", headers)[0] == 400
    status, body = request(endpoint, "POST", "/unknown", "{}", headers)
    assert status == 404 and json.loads(body) == {"error": "Unknown API endpoint."}
    status, body = request(
        endpoint,
        "POST",
        "/api/analyze",
        "",
        {**headers, "Content-Length": str(dashboard.MAX_UPLOAD_BYTES + 1)},
    )
    assert status == 413 and json.loads(body) == {"error": "CSV upload exceeds the 50 MB limit."}
    assert request(endpoint, "GET", "/styles.css")[0] == 200
    assert request(endpoint, "GET", "/app.js")[0] == 200
    assert request(endpoint, "GET", "/favicon.ico")[0] == 404
    status, report = request(endpoint, "GET", "/api/report")
    assert status == 200
    assert report == dashboard.DEMO_REPORT.read_bytes()
    monkeypatch.setattr(dashboard, "DEMO_REPORT", tmp_path / "missing-demo.json")
    assert request(endpoint, "GET", "/api/report")[0] == 404


def test_packaged_asset_responses_and_absent_report(
    endpoint: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Serve exact packaged assets with their media types and a recoverable missing-report response."""
    monkeypatch.setattr(dashboard, "DEMO_REPORT", tmp_path / "missing-demo.json")
    connection = HTTPConnection("127.0.0.1", endpoint, timeout=5)
    try:
        for path, filename, content_type in (
            ("/", "index.html", "text/html"),
            ("/index.html", "index.html", "text/html"),
            ("/styles.css", "styles.css", "text/css"),
            ("/app.js", "app.js", "text/javascript"),
        ):
            connection.request("GET", path)
            response = connection.getresponse()
            body = response.read()
            assert response.status == 200
            assert response.headers.get_content_type() == content_type
            assert response.headers.get_content_charset() == "utf-8"
            assert response.getheader("Content-Length") == str(len(body))
            assert body == (dashboard.WEB_DIR / filename).read_bytes()
        connection.request("GET", "/api/report")
        missing = connection.getresponse()
        assert missing.status == 404
        assert missing.headers.get_content_type() == "application/json"
        assert json.loads(missing.read()) == {"error": "No report found. Run eda-studio first."}
    finally:
        connection.close()


def test_dashboard_analysis_preserves_report_selection_and_benchmark_history(
    endpoint: int, tmp_path: Path
) -> None:
    """Round-trip a valid analysis and retain matching benchmark evidence with its selected roles."""
    payload = {
        **upload(),
        "csv": "code,measure,excluded,target\n1,10,u,0\n2,11,u,1\n1,12,u,0\n2,13,u,1\n1,14,u,0\n2,15,u,1\n",
        "categorical_features": ["code"],
        "excluded_features": ["excluded"],
        "filename": "résumé.csv",
    }
    frame = dashboard.read_csv_stream(StringIO(str(payload["csv"])))
    history = {
        "data_signature": dataframe_signature(frame),
        "target": "target",
        "target_type": "classification",
        "categorical_features": ["code"],
        "excluded_features": ["excluded"],
        "scores": [{"Model": "DummyClassifier", "Mean Balanced Accuracy": 0.5}],
        "summary": {"primary_metric": "Mean Balanced Accuracy"},
    }
    benchmark = tmp_path / "benchmark.json"
    benchmark.write_text(json.dumps(history), encoding="utf-8")
    status, body = request(
        endpoint, "POST", "/api/analyze", json.dumps(payload), {"Content-Type": "application/json"}
    )
    assert status == 200
    assert "résumé.csv".encode() in body
    report = json.loads(body)["report"]
    assert report["meta"]["source_name"] == "résumé.csv"
    assert report["meta"]["features"] == ["code", "measure"]
    assert report["meta"]["benchmark_match"] == "compatible_history"
    assert report["benchmark"] == history
    columns = {entry["feature"]: entry for entry in report["distributions"]}
    assert columns["code"]["kind"] == "categorical"
    assert columns["measure"]["kind"] == "numeric"
    assert columns["excluded"]["role"] == "Excluded from feature analysis"
    report_path = tmp_path / "report.json"
    assert json.loads(report_path.read_bytes()) == report
    read_status, read_back = request(endpoint, "GET", "/api/report")
    assert read_status == 200 and read_back == report_path.read_bytes()
    assert json.loads(benchmark.read_bytes()) == history


@pytest.mark.parametrize(
    "field,value,limits",
    [
        ("cv_splits", True, "2 and 10"),
        ("cv_splits", 1, "2 and 10"),
        ("cv_splits", 11, "2 and 10"),
        ("cv_splits", "2", "2 and 10"),
        ("tree_estimators", 9, "10 and 1000"),
        ("tree_estimators", 1001, "10 and 1000"),
    ],
)
def test_benchmark_resource_limits(
    endpoint: int, tmp_path: Path, field: str, value: object, limits: str
) -> None:
    """Reject invalid resource requests instead of coercing them to valid integers."""
    payload = {**upload(), field: value}
    status, body = request(
        endpoint,
        "POST",
        "/api/benchmark",
        json.dumps(payload),
        {"Content-Type": "application/json"},
    )
    assert status == 400
    assert json.loads(body) == {"error": f"{field} must be between {limits}."}
    assert not (tmp_path / "benchmark.json").exists()


def test_upload_slot_is_acquired_before_body_parsing(
    endpoint: int, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A busy analysis rejects a second upload and leaves health checks available."""
    entered = Event()
    resume = Event()
    parse = dashboard.read_csv_stream

    def pause(stream: TextIO) -> pd.DataFrame:
        """Pause the first ordinary upload at the parser boundary."""
        assert not entered.is_set()
        entered.set()
        assert resume.wait(8)
        return parse(stream)

    monkeypatch.setattr(dashboard, "read_csv_stream", pause)
    body = json.dumps(upload())
    headers = {"Content-Type": "application/json"}
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(request, endpoint, "POST", "/api/analyze", body, headers)
        try:
            assert entered.wait(5)
            for operation in ("analyze", "benchmark"):
                status, payload = request(endpoint, "POST", f"/api/{operation}", body, headers)
                assert status == 503
                assert json.loads(payload) == {
                    "error": "An analysis or benchmark is already in progress."
                }
            assert request(endpoint, "GET", "/api/health")[0] == 200
        finally:
            resume.set()
        assert first.result(timeout=10)[0] == 200
    monkeypatch.setattr(dashboard, "read_csv_stream", parse)
    assert request(endpoint, "POST", "/api/analyze", body, headers)[0] == 200
    assert capsys.readouterr().out.splitlines() == [
        "[web] POST /api/analyze 503 busy unavailable",
        "[web] POST /api/benchmark 503 busy unavailable",
        "[web] GET /api/health 200 none response",
        "[web] POST /api/analyze 200 admitted response",
        "[web] POST /api/analyze 200 admitted response",
    ]


@pytest.mark.parametrize(
    ("lengths", "body", "message"),
    [
        ([], b"", "Expected one decimal Content-Length header."),
        (["1", "1"], b" ", "Expected one decimal Content-Length header."),
        (["\uff15"], b" ", "Expected one decimal Content-Length header."),
        (["unknown"], b" ", "Expected one decimal Content-Length header."),
        (["4"], b"{}", "Incomplete request body."),
    ],
)
def test_upload_reader_requires_one_complete_body(
    lengths: list[str], body: bytes, message: str
) -> None:
    """Validate upload framing at the handler boundary without opening a socket."""
    handler = object.__new__(dashboard.DashboardHandler)
    handler.headers = HTTPMessage()
    for length in lengths:
        handler.headers["Content-Length"] = length
    handler.rfile = BytesIO(body)
    with pytest.raises(ValueError) as error:
        handler._read_upload()  # pyright: ignore[reportPrivateUsage]  # Test the framing boundary.
    assert str(error.value) == message


def test_json_decoder_rejects_duplicate_nested_names() -> None:
    """A repeated field has no unique interpretation for the request or cache."""
    with pytest.raises(ValueError, match="Duplicate JSON object key"):
        decode_json('{"options":{"target":"first","target":"second"}}')


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        ("timeout", 504),
        ("failed", 422),
        ("missing", 500),
        ("stale", 500),
        ("wrong-dataset", 500),
        ("mismatched", 500),
        ("unavailable", 500),
    ],
)
def test_benchmark_worker_failure(
    endpoint: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
    expected: int,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test transport handling of worker failures without actually waiting for a timeout."""
    report = tmp_path / "report.json"
    if outcome == "stale":
        report.write_text('{"recommendation":{"benchmark_available":true}}', encoding="utf-8")
    before = report.read_bytes() if report.exists() else None

    calls: list[tuple[list[str], dict[str, object]]] = []

    def worker(command: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        """Simulate only the external process boundary; retain real request processing."""
        calls.append((command, options))
        if outcome == "timeout":
            raise subprocess.TimeoutExpired(command, dashboard.BENCHMARK_TIMEOUT_SECONDS)
        if outcome in {"wrong-dataset", "mismatched", "unavailable"}:
            paths = dict(
                arg.split("=", 1) for arg in command if arg.startswith("--") and "=" in arg
            )
            data = dashboard.read_csv_stream(StringIO(str(upload()["csv"])))
            benchmark = {
                "data_signature": "stale"
                if outcome == "wrong-dataset"
                else dataframe_signature(data),
                "target": "target",
                "target_type": "classification",
                "scores": [{"Model": "DummyClassifier", "Mean Balanced Accuracy": 0.5}],
                "summary": {"primary_metric": "Mean Balanced Accuracy"},
            }
            Path(paths["--output"]).write_text(json.dumps(benchmark), encoding="utf-8")
            Path(paths["--report-output"]).write_text(
                json.dumps(
                    {
                        "benchmark": {} if outcome == "mismatched" else benchmark,
                        "recommendation": {"benchmark_available": outcome != "unavailable"},
                    }
                ),
                encoding="utf-8",
            )
        return subprocess.CompletedProcess(
            command, 1 if outcome == "failed" else 0, "", "private traceback"
        )

    monkeypatch.setattr(subprocess, "run", worker)
    status, body = request(
        endpoint,
        "POST",
        "/api/benchmark",
        json.dumps(upload()),
        {"Content-Type": "application/json"},
    )
    assert status == expected
    assert len(calls) == 1
    command, options = calls[0]
    assert command[1:5] == ["-W", "error", "-m", "eda_studio.cli"]
    assert options == {
        "timeout": dashboard.BENCHMARK_TIMEOUT_SECONDS,
        "capture_output": True,
        "text": True,
        "check": False,
    }
    expected_error = {
        504: "Benchmark exceeded the 30-minute execution limit.",
        422: "Benchmark execution failed; run the CLI locally for details.",
        500: "Benchmark failed. Run the CLI locally for details.",
    }
    assert json.loads(body) == {"error": expected_error[expected]}
    assert b"private traceback" not in body
    category = {422: "worker_failed", 500: "server_failure", 504: "worker_timeout"}[expected]
    assert (
        capsys.readouterr().out.strip()
        == f"[web] POST /api/benchmark {expected} admitted {category}"
    )
    assert not (tmp_path / "benchmark.json").exists()
    if before is not None:
        assert report.read_bytes() == before
    else:
        assert not report.exists()


@pytest.mark.parametrize("identity", ["exact", "wrong_typed_data"])
@pytest.mark.usefixtures("ascii_text_default")
def test_benchmark_worker_only_publishes_fresh_verified_outputs(
    endpoint: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, identity: str
) -> None:
    """Verify two worker attempts use private staging and preserve prior outputs on mismatch."""
    values = upload()
    values.update(
        {
            "csv": "x,label,omit,target\n1,été,u,0\n2,b,u,1\n3,a,u,0\n4,b,u,1\n5,a,u,0\n6,b,u,1\n",
            "filename": "analysis café.csv",
            "categorical_features": ["label"],
            "excluded_features": ["omit"],
            "cv_splits": 3,
            "tree_estimators": 23,
        }
    )
    csv_text = str(values["csv"])
    frame = dashboard.read_csv_stream(StringIO(csv_text))
    signature = dataframe_signature(frame)
    expected_benchmark: dict[str, Any] = {
        "data_signature": signature,
        "target": "target",
        "target_type": "classification",
        "categorical_features": ["label"],
        "excluded_features": ["omit"],
        "scores": [{"Model": "DummyClassifier", "Mean Balanced Accuracy": 0.5}],
        "summary": {"primary_metric": "Mean Balanced Accuracy"},
    }
    experiment: dict[str, object] = {
        "schema": 1,
        "typed_data_signature": (
            typed_dataframe_signature(frame, signature) if identity == "exact" else "wrong-type"
        ),
        **{
            key: expected_benchmark[key]
            for key in (
                "data_signature",
                "target",
                "target_type",
                "categorical_features",
                "excluded_features",
            )
        },
    }
    expected_benchmark["experiment"] = experiment
    expected_benchmark["experiment_id"] = benchmark_experiment_id(experiment)
    expected_report = {
        "benchmark": expected_benchmark,
        "recommendation": {"benchmark_available": True},
        "meta": {"source_name": "analysis café.csv"},
    }

    report = tmp_path / "report.json"
    benchmark = tmp_path / "benchmark.json"
    previous = b'{"saved":"previous"}'
    report.write_bytes(previous)
    benchmark.write_bytes(previous)
    staging: list[Path] = []
    worker_errors: list[Exception] = []

    def verified_worker(command: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        """Inspect the ordinary worker contract and write only its staged artifacts."""
        assert options == {
            "capture_output": True,
            "text": True,
            "timeout": dashboard.BENCHMARK_TIMEOUT_SECONDS,
            "check": False,
        }
        assert command[:6] == [sys.executable, "-W", "error", "-m", "eda_studio.cli", "benchmark"]
        assert command[-4:] == ["--categorical", "label", "--exclude", "omit"]
        flags = dict(arg.split("=", 1) for arg in command[6:-4])
        assert {
            key: flags[key]
            for key in ("--source-name", "--target", "--task", "--cv-splits", "--tree-estimators")
        } == {
            "--source-name": "analysis café.csv",
            "--target": "target",
            "--task": "classification",
            "--cv-splits": "3",
            "--tree-estimators": "23",
        }
        staged_csv, staged_report, staged_benchmark = (
            Path(flags[key]) for key in ("--input", "--report-output", "--output")
        )
        assert staged_csv.read_text(encoding="utf-8") == csv_text
        assert staged_csv.parent == staged_report.parent == staged_benchmark.parent
        assert staged_csv.parent not in {tmp_path, *staging}
        assert not staged_report.exists() and not staged_benchmark.exists()
        staging.append(staged_csv.parent)
        staged_report.write_text(json.dumps(expected_report, ensure_ascii=False), encoding="utf-8")
        staged_benchmark.write_text(json.dumps(expected_benchmark), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "private stdout", "private stderr")

    def worker(command: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        """Report fixture failures on the test thread outside the generic HTTP error handler."""
        try:
            return verified_worker(command, **options)
        except Exception as error:
            worker_errors.append(error)
            raise

    monkeypatch.setattr(subprocess, "run", worker)
    for _ in range(2):
        status, body = request(
            endpoint,
            "POST",
            "/api/benchmark",
            json.dumps(values),
            {"Content-Type": "application/json"},
        )
        if worker_errors:
            raise worker_errors[0]
        if identity == "exact":
            assert status == 200 and json.loads(body) == {"status": "ok", "report": expected_report}
            assert json.loads(benchmark.read_bytes()) == expected_benchmark
            assert json.loads(report.read_bytes()) == expected_report
        else:
            assert status == 500
            assert json.loads(body) == {
                "error": "Benchmark failed. Run the CLI locally for details."
            }
            assert benchmark.read_bytes() == report.read_bytes() == previous
        assert b"private stdout" not in body and b"private stderr" not in body
        assert all(not path.exists() for path in staging)
    assert len(staging) == 2


def test_non_loopback_binding_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject a non-loopback address before any socket can be bound."""

    def reject_bind(*args: object, **kwargs: object) -> None:
        """Fail immediately if the host check ever permits a listener."""
        raise AssertionError("attempted to bind a non-loopback listener")

    monkeypatch.setattr(dashboard, "DashboardHTTPServer", reject_bind)
    with pytest.raises(ValueError, match="loopback binding"):
        dashboard.serve_dashboard("0.0.0.0", report_path=tmp_path / "report.json")  # noqa: S104 - rejected input only


def test_dashboard_rejects_shared_report_path(tmp_path: Path) -> None:
    """Prevent an analysis report from overwriting its associated benchmark."""
    path = tmp_path / "report.json"
    with pytest.raises(ValueError, match="different paths"):
        dashboard.make_handler(path, path)


def test_connection_budget_releases_slots_after_dispatch_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed thread start frees capacity and excess connections stay out of dispatch."""
    monkeypatch.setattr(dashboard, "MAX_HTTP_CONNECTIONS", 1)
    accepted: list[socket.socket] = []
    worker_failures: list[tuple[socket.socket, tuple[str, int]]] = []

    def dispatch(
        server: ThreadingHTTPServer, connection: socket.socket, address: tuple[str, int]
    ) -> None:
        """Hold a connection at dispatch and simulate one failed thread start."""
        accepted.append(connection)
        if len(accepted) == 1:
            raise RuntimeError("thread start failed")

    def failed_cleanup(
        server: ThreadingHTTPServer, connection: socket.socket, address: tuple[str, int]
    ) -> None:
        """Exercise the fallback cleanup after the parent thread handler fails."""
        raise OSError("connection cleanup failed")

    def record_error(
        server: ThreadingHTTPServer, connection: socket.socket, address: tuple[str, int]
    ) -> None:
        """Record which admitted connection failed cleanup."""
        worker_failures.append((connection, address))

    monkeypatch.setattr(dashboard.DashboardHTTPServer, "handle_error", record_error)
    monkeypatch.setattr(ThreadingHTTPServer, "process_request", dispatch)
    monkeypatch.setattr(ThreadingHTTPServer, "process_request_thread", failed_cleanup)
    handler = dashboard.make_handler(tmp_path / "report.json", tmp_path / "benchmark.json")
    with dashboard.DashboardHTTPServer(("127.0.0.1", 0), handler) as server:
        failed, peer_a = socket.socketpair()
        active, peer_b = socket.socketpair()
        extra, peer_c = socket.socketpair()
        with failed, peer_a, active, peer_b, extra, peer_c:
            address = ("127.0.0.1", 0)
            with pytest.raises(RuntimeError, match="thread start failed"):
                server.process_request(failed, address)
            server.process_request(active, address)
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(server.process_request, extra, address)
                try:
                    future.result(timeout=1)
                    assert accepted == [failed, active]
                    assert extra.fileno() == -1
                finally:
                    server.process_request_thread(active, address)
            assert active.fileno() == -1
            assert worker_failures == [(active, address)]
            server.process_request(failed, address)
            assert accepted == [failed, active, failed]
            server.process_request_thread(failed, address)


def test_dashboard_closes_listener_on_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exercise actual socket creation and graceful cleanup at the lifecycle boundary."""
    listeners: list[ThreadingHTTPServer] = []

    def stop(server: ThreadingHTTPServer, poll_interval: float = 0.5) -> None:
        """Deliver a controlled interrupt after the real listener has been bound."""
        assert server.socket.fileno() >= 0
        listeners.append(server)
        raise KeyboardInterrupt

    monkeypatch.setattr(ThreadingHTTPServer, "serve_forever", stop)
    with warnings.catch_warnings():
        dashboard.serve_dashboard(
            port=0, report_path=tmp_path / "report.json", benchmark_path=tmp_path / "benchmark.json"
        )
    assert len(listeners) == 1
    assert listeners[0].socket.fileno() == -1
    output = capsys.readouterr().out
    assert "Dashboard running at http://127.0.0.1:0/" in output
    assert "Press Ctrl+C to stop." in output
    assert "analysed locally" in output
    assert "Stopping dashboard..." in output


def test_non_tcp_handler_address_is_rejected(tmp_path: Path) -> None:
    """Reject a dashboard handler without an IPv4 host and port pair."""
    with ThreadingHTTPServer(
        ("127.0.0.1", 0),
        dashboard.make_handler(tmp_path / "report.json", tmp_path / "benchmark.json"),
        bind_and_activate=False,
    ) as server:
        handler = object.__new__(dashboard.DashboardHandler)
        handler.server = server
        handler.headers = HTTPMessage()
        handler.headers["Host"] = "127.0.0.1"
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(server, "server_address", ("127.0.0.1",))
            response: list[tuple[int, str]] = []

            def send_error(status: int, body: dict[str, str]) -> None:
                """Capture the HTTP status before any transport write."""
                response.append((status, body["error"]))

            patch.setattr(handler, "_json", send_error)
            handler.do_GET()
        assert response == [(403, "Non-local request rejected.")]


def test_dashboard_module_opens_only_the_local_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the module entry point without opening an actual browser or binding its fixed port."""
    import socketserver
    import webbrowser
    from threading import Event

    visited: list[str] = []
    ready = Event()

    def launch(url: str) -> bool:
        """Record the URL handed to the system browser."""
        visited.append(url)
        ready.set()
        return True

    def no_bind(server: socketserver.TCPServer) -> None:
        """Avoid reserving the default port in the test host."""

    def stop(server: socketserver.BaseServer, poll_interval: float = 0.5) -> None:
        """Return only after the spawned browser request has been observed."""
        if not ready.wait(timeout=2):
            raise AssertionError("Dashboard did not request a browser")

    monkeypatch.setattr(webbrowser, "open", launch)
    monkeypatch.setattr(socketserver.TCPServer, "server_bind", no_bind)
    monkeypatch.setattr(socketserver.TCPServer, "server_activate", no_bind)
    monkeypatch.setattr(socketserver.BaseServer, "serve_forever", stop)
    assert dashboard.__file__ is not None
    with warnings.catch_warnings():
        runpy.run_path(dashboard.__file__, run_name="__main__")
    assert visited == ["http://127.0.0.1:8765/"]


@pytest.mark.parametrize(
    ("method", "path", "status", "media_type"),
    [
        ("GET", "/", 200, "text/html"),
        ("GET", "/api/health", 200, "application/json"),
        ("GET", "/api/report", 200, "application/json"),
        ("GET", "/app.js", 200, "text/javascript"),
        ("GET", "/styles.css", 200, "text/css"),
        ("GET", "/favicon.ico", 404, "text/html"),
        ("GET", "/missing", 404, "text/html"),
        ("GET", "/apix", 404, "text/html"),
        ("GET", "/api", 404, "application/json"),
        ("GET", "/api/", 404, "application/json"),
        ("GET", "/api/health/?q=1", 404, "application/json"),
        ("GET", "/api/report/", 404, "application/json"),
        ("GET", "/api/unknown", 404, "application/json"),
        ("GET", "/api/actuator/health", 404, "application/json"),
        ("HEAD", "/", 501, "text/html"),
    ],
)
def test_report_transport_sets_framing_and_privacy_headers(
    endpoint: int, method: str, path: str, status: int, media_type: str
) -> None:
    """Require the same privacy policy on application responses and standard-library errors."""
    connection = HTTPConnection("127.0.0.1", endpoint, timeout=5)
    try:
        connection.request(method, path)
        response = connection.getresponse()
        body = response.read()
        assert response.status == status
        assert response.headers.get_content_type() == media_type
        assert response.getheader("Server") is None
        dates = response.headers.get_all("Date")
        assert dates is not None and len(dates) == 1
        assert parsedate_to_datetime(dates[0]).tzname() == "UTC"
        assert b"EDA Studio v" not in body and b"Python/" not in body
        if path == "/api/health":
            assert json.loads(body) == {"status": "ok"}
        if status == 404 and media_type == "application/json":
            assert json.loads(body) == {"error": "Unknown API endpoint."}
        if method == "GET":
            assert response.getheader("Content-Length") == str(len(body))
        expected = {
            "cache-control": "no-store",
            "x-content-type-options": "nosniff",
            "x-frame-options": "DENY",
            "referrer-policy": "no-referrer",
            "permissions-policy": "camera=(), microphone=(), geolocation=()",
            "cross-origin-resource-policy": "same-origin",
            "cross-origin-opener-policy": "same-origin",
            "cross-origin-embedder-policy": "require-corp",
        }
        headers = response.getheaders()
        for header, value in expected.items():
            assert [sent for name, sent in headers if name.lower() == header] == [value]
        policy = response.getheader("Content-Security-Policy")
        assert isinstance(policy, str)
        directives = {directive.strip() for directive in policy.split(";") if directive.strip()}
        assert directives == {
            "default-src 'self'",
            "script-src 'self'",
            "style-src 'self'",
            "img-src 'self' data:",
            "frame-ancestors 'none'",
            "base-uri 'none'",
            "form-action 'self'",
        }
    finally:
        connection.close()


def test_dashboard_applies_finite_socket_timeout_to_accepted_connections(tmp_path: Path) -> None:
    """Verify the installed handler enables bounded socket I/O on a normal request."""
    timeouts: list[float | None] = []

    class RecordingHandler(dashboard.DashboardHandler):
        """Observe the accepted loopback socket before serving a health request."""

        report_path = tmp_path / "report.json"
        benchmark_path = tmp_path / "benchmark.json"

        def do_GET(self) -> None:
            """Record the actual socket timeout before returning the response."""
            timeouts.append(self.connection.gettimeout())
            super().do_GET()

    with ThreadingHTTPServer(("127.0.0.1", 0), RecordingHandler) as server:
        thread = Thread(target=server.handle_request, daemon=True)
        thread.start()
        assert request(server.server_port, "GET", "/api/health")[0] == 200
        thread.join(timeout=5)
    assert timeouts == [10.0]


@pytest.mark.parametrize("explicit", [False, True])
def test_upload_to_worker_options(
    endpoint: int, monkeypatch: pytest.MonkeyPatch, explicit: bool
) -> None:
    """Preserve Unicode data and normalize display names before starting a benchmark."""
    csv = "city,code,value\nCórdoba,1,3\nRosario,2,4\n"
    payload: dict[str, object] = {"csv": csv, "target": " value ", "task_type": " regression "}
    if explicit:
        payload.update(
            filename=r"exports\daily\sales.csv",
            categorical_features=["code"],
            excluded_features=["city"],
            cv_splits=3,
            tree_estimators=40,
        )
    calls: list[tuple[list[str], bytes]] = []

    def capture(command: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        """Record the actual temporary input while it exists and simulate worker failure."""
        path = Path(
            next(arg.removeprefix("--input=") for arg in command if arg.startswith("--input="))
        )
        calls.append((command, path.read_bytes()))
        return subprocess.CompletedProcess(command, 1, "", "")

    monkeypatch.setattr(subprocess, "run", capture)
    status, _ = request(
        endpoint,
        "POST",
        "/api/benchmark",
        json.dumps(payload),
        {"Content-Type": "application/json"},
    )
    assert status == 422
    ((argv, contents),) = calls
    assert contents == csv.encode("utf-8")
    assert argv[:6] == [sys.executable, "-W", "error", "-m", "eda_studio.cli", "benchmark"]
    assert "--target=value" in argv and "--task=regression" in argv
    assert ("--source-name=sales.csv" if explicit else "--source-name=uploaded.csv") in argv
    assert ("--cv-splits=3" if explicit else "--cv-splits=5") in argv
    assert ("--tree-estimators=40" if explicit else "--tree-estimators=200") in argv
    if explicit:
        assert argv[-4:] == ["--categorical", "code", "--exclude", "city"]
    else:
        assert "--categorical" not in argv and "--exclude" not in argv


def test_dashboard_opens_requested_local_url_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Open the advertised URL on a background thread only when requested."""
    from threading import current_thread

    opened = Event()
    visits: list[tuple[str, bool]] = []

    def browser_thread(*, target: object, args: tuple[str], daemon: bool) -> Thread:
        """Validate dispatch in the caller so malformed arguments fail before thread startup."""
        assert target is visit
        assert args == ("http://localhost:0/",)
        return Thread(target=visit, args=args, daemon=daemon)

    def visit(url: str) -> bool:
        """Record browser dispatch without opening a desktop application."""
        visits.append((url, current_thread().daemon))
        opened.set()
        return True

    def stop(server: ThreadingHTTPServer, poll_interval: float = 0.5) -> None:
        """Wait for dispatch before returning from the simulated event loop."""
        assert opened.wait(3)

    monkeypatch.setattr(dashboard, "Thread", browser_thread)
    monkeypatch.setattr(dashboard.webbrowser, "open", visit)
    monkeypatch.setattr(ThreadingHTTPServer, "serve_forever", stop)
    with warnings.catch_warnings():
        dashboard.serve_dashboard(
            "localhost",
            0,
            report_path=tmp_path / "report.json",
            benchmark_path=tmp_path / "benchmark.json",
            open_browser=True,
        )
    assert visits == [("http://localhost:0/", True)]


def test_upload_at_exact_size_limit_preserves_unicode(
    endpoint: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Measure the inclusive limit in encoded bytes while using a small synthetic upload."""
    data = upload()
    data["filename"] = "café.csv"
    # HTTPConnection encodes text as Latin-1, so send JSON escapes on the wire.
    body = json.dumps(data, ensure_ascii=True)
    monkeypatch.setattr(dashboard, "MAX_UPLOAD_BYTES", len(body.encode("ascii")))
    status, payload = request(
        endpoint, "POST", "/api/analyze", body, {"Content-Type": "application/json"}
    )
    assert status == 200
    assert json.loads(payload)["report"]["meta"]["source_name"] == "café.csv"


def test_same_origin_and_authority_components(endpoint: int) -> None:
    """Admit a real localhost origin while rejecting query and fragment authorities."""
    host = f"localhost:{endpoint}"
    headers = {"Host": host, "Origin": f"http://{host}"}
    assert request(endpoint, "GET", "/api/health", headers=headers)[0] == 200
    for suffix in ("?query", "#fragment"):
        assert request(endpoint, "GET", "/api/health", headers={"Host": host + suffix})[0] == 403


def test_transfer_coding_is_rejected_before_analysis(endpoint: int) -> None:
    """Reject transfer coding even for an otherwise valid JSON upload with a length."""
    headers = {"Content-Type": "application/json", "Transfer-Encoding": "identity"}
    assert request(endpoint, "POST", "/api/analyze", json.dumps(upload()), headers)[0] == 415


def test_resource_ceiling_reaches_worker(endpoint: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both inclusive maxima must reach worker dispatch without fitting a large model."""
    commands: list[list[str]] = []

    def worker(command: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        """Capture bounded arguments and simulate a failed external job."""
        commands.append(command)
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(subprocess, "run", worker)
    body = json.dumps(upload() | {"cv_splits": 10, "tree_estimators": 1000})
    assert (
        request(endpoint, "POST", "/api/benchmark", body, {"Content-Type": "application/json"})[0]
        == 422
    )
    assert "--cv-splits=10" in commands[0] and "--tree-estimators=1000" in commands[0]


def test_nonfinite_response_fails_closed(endpoint: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never emit a nonstandard numeric token if a report collaborator returns infinity."""

    def invalid(*args: object, **kwargs: object) -> dict[str, object]:
        """Inject an invalid analytical value."""
        return {"bad": float("inf")}

    def sink(report: dict[str, object], path: Path) -> Path:
        """Isolate wire serialization from the independent file serializer."""
        return path

    monkeypatch.setattr(dashboard, "build_analysis_report", invalid)
    monkeypatch.setattr(dashboard, "write_report", sink)
    status, body = request(
        endpoint, "POST", "/api/analyze", json.dumps(upload()), {"Content-Type": "application/json"}
    )
    assert status == 400 and b"Infinity" not in body


def test_dashboard_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the default loopback port, report destinations, handler and opt-in browser."""
    monkeypatch.chdir(tmp_path)

    def listen(
        address: tuple[str, int], handler: type[dashboard.DashboardHandler]
    ) -> dashboard.DashboardHTTPServer:
        """Inspect the public startup settings without reserving a fixed machine port."""
        assert address == ("127.0.0.1", 8765)
        assert issubclass(handler, dashboard.DashboardHandler)
        assert handler.report_path == tmp_path / "reports/latest/report.json"
        assert handler.benchmark_path == tmp_path / "reports/latest/benchmark.json"
        return listener((address[0], 0), handler)

    def stop(server: ThreadingHTTPServer, poll_interval: float = 0.5) -> None:
        """Return immediately after binding the ephemeral test listener."""

    listener = dashboard.DashboardHTTPServer
    monkeypatch.setattr(dashboard, "DashboardHTTPServer", listen)
    monkeypatch.setattr(ThreadingHTTPServer, "serve_forever", stop)

    def unexpected_thread(**options: object) -> Thread:
        """Fail synchronously before any unrequested browser thread can race teardown."""
        raise AssertionError("Browser launch requires explicit opt-in")

    monkeypatch.setattr(dashboard, "Thread", unexpected_thread)
    with warnings.catch_warnings():
        dashboard.serve_dashboard()


def test_upload_csv_is_required(endpoint: int, tmp_path: Path) -> None:
    """Reject a missing CSV before attempting to parse or publish a report."""
    fields = upload()
    fields.pop("csv")
    status, body = request(
        endpoint, "POST", "/api/analyze", json.dumps(fields), {"Content-Type": "application/json"}
    )
    assert status == 400
    assert json.loads(body) == {"error": "CSV content is empty."}
    assert not (tmp_path / "report.json").exists()


def test_upload_bom_preserves_column_names(endpoint: int) -> None:
    """Remove an initial byte order mark without stripping a legitimate column prefix."""
    fields = upload()
    headers = {"Content-Type": "application/json"}
    fields["csv"] = "\ufeffXylophone,target\n1,0\n2,1\n3,0\n4,1\n5,0\n6,1\n"
    status, body = request(endpoint, "POST", "/api/analyze", json.dumps(fields), headers)
    assert status == 200
    assert json.loads(body)["report"]["meta"]["features"] == ["Xylophone"]

    fields["csv"] = "\ufeffx,x,target\n1,2,0\n2,3,1\n3,4,0\n4,5,1\n5,6,0\n6,7,1\n"
    status, body = request(endpoint, "POST", "/api/analyze", json.dumps(fields), headers)
    assert status == 400
    assert "unique non-empty column names" in json.loads(body)["error"]


def test_health_requires_authority_and_logs_response_status(
    endpoint: int, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reject a request without an authority and retain its actual status in the access log."""
    conn = HTTPConnection("127.0.0.1", endpoint, timeout=5)
    try:
        conn.putrequest("GET", "/api/health", skip_host=True)
        conn.endheaders()
        response = conn.getresponse()
        assert response.status == 403
        assert json.loads(response.read()) == {"error": "Non-local request rejected."}
    finally:
        conn.close()
    assert capsys.readouterr().out.strip() == "[web] GET /api/health 403 none forbidden"


def test_explicit_response_reason_reaches_the_client() -> None:
    """Preserve the caller's status phrase through the dashboard response override."""

    class StatusHandler(dashboard.DashboardHandler):
        """Emit a standard status with a caller-provided explanation."""

        def do_GET(self) -> None:
            """Send a response with no body and an explicit reason."""
            self.send_response(204, "No report selected")
            self.end_headers()

    with ThreadingHTTPServer(("127.0.0.1", 0), StatusHandler) as server:
        thread = Thread(target=server.handle_request, daemon=True)
        thread.start()
        client = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            client.request("GET", "/")
            with client.getresponse() as response:
                assert response.status == 204
                assert response.reason == "No report selected"
                assert response.read() == b""
        finally:
            client.close()
            thread.join(timeout=5)


def test_http_diagnostics_hide_untrusted_request_data(
    endpoint: int, capsys: pytest.CaptureFixture[str]
) -> None:
    """Prevent path, query, identity, header, body and raw method leakage on error paths."""
    headers = {"Authorization": "Bearer private-token", "Content-Type": "application/json"}
    assert request(endpoint, "GET", "/api/health?secret=private-query", None, headers)[0] == 200
    assert request(endpoint, "GET", "/private-name", None, headers)[0] == 404
    assert request(endpoint, "PRIVATE", "/another-private-name", None, headers)[0] == 501
    assert request(endpoint, "POST", "/api/analyze", "private-body", headers)[0] == 400
    assert capsys.readouterr().out.splitlines() == [
        "[web] GET /api/health 200 none response",
        "[web] transport error",
        "[web] GET other 404 none missing",
        "[web] transport error",
        "[web] other other 501 none response",
        "[web] POST /api/analyze 400 admitted validation",
    ]


def test_unhandled_transport_error_omits_client_and_exception(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Preserve a fixed failure event without recording private exception details."""
    handler = dashboard.make_handler(tmp_path / "report.json", tmp_path / "benchmark.json")
    with (
        dashboard.DashboardHTTPServer(("127.0.0.1", 0), handler) as server,
        socket.socket() as conn,
    ):
        try:
            raise OSError("private dataset filename")
        except OSError:
            server.handle_error(conn, ("127.0.0.1", 1234))
    output = capsys.readouterr()
    assert output.out.strip() == "[web] handler failure" and not output.err


def test_diagnostics_reach_redirected_output_before_shutdown(
    endpoint: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Make sanitized response and parser events observable while the listener is running."""
    buffer = BytesIO()
    with TextIOWrapper(buffer, encoding="utf-8") as output, monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", output)
        assert request(endpoint, "HEAD", "/api/report")[0] == 501
        assert buffer.getvalue().splitlines() == [
            b"[web] transport error",
            b"[web] HEAD /api/report 501 none response",
        ]
        with socket.create_connection(("127.0.0.1", endpoint), timeout=5) as conn:
            conn.sendall(b"private-invalid-line\r\n")
            while conn.recv(4096):
                pass
        assert buffer.getvalue().splitlines()[2:] == [
            b"[web] transport error",
            b"[web] other other 400 none validation",
        ]


def test_standalone_diagnostics_are_immediate_and_do_not_reuse_admission(tmp_path: Path) -> None:
    """Verify standalone logging callbacks even before a request path or status is available."""
    handler = dashboard.DashboardHandler.__new__(dashboard.DashboardHandler)
    handler.command = "POST"
    handler.admission = "busy"
    buffer = BytesIO()
    with (
        dashboard.DashboardHTTPServer(("127.0.0.1", 0), type(handler)) as server,
        socket.socket() as conn,
        TextIOWrapper(buffer, encoding="utf-8") as output,
        redirect_stdout(output),
    ):
        handler.log_request(503)
        handler.log_request()
        assert buffer.getvalue().splitlines() == [
            b"[web] POST other 503 busy unavailable",
            b"[web] POST other 0 none response",
        ]
        handler.log_message("private path %s", tmp_path)
        assert buffer.getvalue().splitlines()[-1] == b"[web] transport error"
        server.handle_error(conn, ("127.0.0.1", 1234))
        assert buffer.getvalue().splitlines()[-1] == b"[web] handler failure"
