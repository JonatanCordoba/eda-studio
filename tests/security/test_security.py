"""Exercise local HTTP request origin and parser controls."""

import json
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from eda_studio.server import make_handler


def test_http_rejects_untrusted_origin_and_content_type(tmp_path: Path) -> None:
    """Reject off-origin access and non-JSON writes before parsing a dataset."""
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), make_handler(tmp_path / "report.json", tmp_path / "benchmark.json")
    )
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        conn.request("GET", "/api/report", headers={"Host": "untrusted.invalid"})
        response = conn.getresponse()
        assert response.status == 403
        assert json.loads(response.read()) == {"error": "Non-local request rejected."}
        conn.request(
            "POST",
            "/api/analyze",
            body="{}",
            headers={"Content-Type": "application/json", "Origin": "https://untrusted.invalid"},
        )
        response = conn.getresponse()
        assert response.status == 403
        assert json.loads(response.read()) == {"error": "Non-local request rejected."}
        conn.request("POST", "/api/analyze", body="{}", headers={"Content-Type": "text/plain"})
        response = conn.getresponse()
        assert response.status == 415
        assert json.loads(response.read()) == {
            "error": "Expected a JSON request with Content-Length."
        }
        conn.request("GET", "/../../pyproject.toml")
        response = conn.getresponse()
        assert response.status == 404
        response.read()
    finally:
        conn.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_benchmark_rejects_cli_option_injection(tmp_path: Path) -> None:
    """Never interpret an uploaded column name as a benchmark CLI switch."""
    report = tmp_path / "report.json"
    benchmark = tmp_path / "benchmark.json"
    forbidden = tmp_path / "unexpected.json"
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(report, benchmark))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        request = {
            "csv": "x,target\n1,0\n2,1\n3,0\n4,1\n",
            "target": "target",
            "task_type": "classification",
            "categorical_features": ["--report-output", str(forbidden)],
            "cv_splits": 2,
            "tree_estimators": 10,
        }
        conn.request(
            "POST",
            "/api/benchmark",
            body=json.dumps(request),
            headers={"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        assert response.status == 400
        assert b"cannot begin with a dash" in response.read()
        assert not forbidden.exists()
        assert not benchmark.exists()
        assert not report.exists()
    finally:
        conn.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
