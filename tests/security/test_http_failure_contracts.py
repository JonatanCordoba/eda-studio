"""Verify HTTP rejection, worker failures and report isolation over loopback."""

from __future__ import annotations

import json
import runpy
import socket
import subprocess
import warnings
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection, HTTPMessage
from http.server import ThreadingHTTPServer
from io import BytesIO, StringIO
from pathlib import Path
from threading import Event, Thread
from typing import Any, TextIO

import pandas as pd
import pytest

from eda_studio import server as dashboard
from eda_studio.data.schema import dataframe_signature
from eda_studio.reporting.storage import decode_json


@pytest.fixture
def endpoint(tmp_path: Path) -> Iterator[int]:
    """Start an isolated real HTTP listener with private artifact paths."""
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
        response = connection.getresponse()
        return response.status, response.read()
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
        ([], "JSON object"),
        ({"csv": ""}, "CSV content is empty"),
        ({"target": 42}, "must be strings"),
        ({"target": " "}, "target column name"),
        ({"target": "absent"}, "not found"),
        ({"categorical_features": "x"}, "list of non-empty"),
        ({"excluded_features": [42]}, "list of non-empty"),
        ({"task_type": "not-a-task"}, "task_type"),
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
    assert message in json.loads(body)["error"]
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
    assert request(endpoint, "POST", "/api/analyze", "", headers)[0] == 400
    assert request(endpoint, "POST", "/api/analyze", "{", headers)[0] == 400
    assert request(endpoint, "POST", "/unknown", "{}", headers)[0] == 404
    assert (
        request(
            endpoint,
            "POST",
            "/api/analyze",
            "",
            {**headers, "Content-Length": str(dashboard.MAX_UPLOAD_BYTES + 1)},
        )[0]
        == 413
    )
    assert request(endpoint, "GET", "/styles.css")[0] == 200
    assert request(endpoint, "GET", "/app.js")[0] == 200
    assert request(endpoint, "GET", "/favicon.ico")[0] == 404
    status, report = request(endpoint, "GET", "/api/report")
    assert status == 200
    assert report == dashboard.DEMO_REPORT.read_bytes()
    monkeypatch.setattr(dashboard, "DEMO_REPORT", tmp_path / "missing-demo.json")
    assert request(endpoint, "GET", "/api/report")[0] == 404


@pytest.mark.parametrize("value", [True, 1, 11, "2"])
def test_benchmark_resource_limits(endpoint: int, tmp_path: Path, value: object) -> None:
    """Reject invalid resource requests instead of coercing them to valid integers."""
    payload = {**upload(), "cv_splits": value}
    status, body = request(
        endpoint,
        "POST",
        "/api/benchmark",
        json.dumps(payload),
        {"Content-Type": "application/json"},
    )
    assert status == 400
    assert "cv_splits" in json.loads(body)["error"]
    assert not (tmp_path / "benchmark.json").exists()


def test_upload_slot_is_acquired_before_body_parsing(
    endpoint: int, monkeypatch: pytest.MonkeyPatch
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
            assert request(endpoint, "POST", "/api/analyze", body, headers)[0] == 503
            assert request(endpoint, "GET", "/api/health")[0] == 200
        finally:
            resume.set()
        assert first.result(timeout=10)[0] == 200
    monkeypatch.setattr(dashboard, "read_csv_stream", parse)
    assert request(endpoint, "POST", "/api/analyze", body, headers)[0] == 200


@pytest.mark.parametrize(
    ("lengths", "body", "message"),
    [
        ([], b"", "Content-Length"),
        (["1", "1"], b" ", "Content-Length"),
        (["\uff15"], b" ", "Content-Length"),
        (["unknown"], b" ", "Content-Length"),
        (["4"], b"{}", "Incomplete"),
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
    with pytest.raises(ValueError, match=message):
        handler._read_upload()  # pyright: ignore[reportPrivateUsage]  # Test the framing boundary.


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
    endpoint: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str, expected: int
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
    assert options["timeout"] == dashboard.BENCHMARK_TIMEOUT_SECONDS
    assert b"private traceback" not in body
    assert not (tmp_path / "benchmark.json").exists()
    if before is not None:
        assert report.read_bytes() == before
    else:
        assert not report.exists()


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
    assert "Stopping dashboard" in capsys.readouterr().out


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


def test_report_transport_sets_framing_and_privacy_headers(endpoint: int) -> None:
    """Require a complete response and security headers on ordinary dashboard requests."""
    connection = HTTPConnection("127.0.0.1", endpoint, timeout=5)
    try:
        connection.request("GET", "/api/health")
        response = connection.getresponse()
        body = response.read()
        assert response.status == 200 and json.loads(body) == {"status": "ok"}
        expected = {
            "content-type": "application/json; charset=utf-8",
            "content-length": str(len(body)),
            "cache-control": "no-store",
            "x-content-type-options": "nosniff",
            "x-frame-options": "DENY",
            "referrer-policy": "no-referrer",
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
            "style-src 'self' 'unsafe-inline'",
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
