"""Small local HTTP server for the HTML report viewer and CSV upload API."""

from __future__ import annotations

import json
import subprocess
import sys
import warnings
import webbrowser
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from typing import Any, cast
from urllib.parse import urlparse

import pandas as pd

from eda_studio import __version__
from eda_studio.application import build_analysis_report
from eda_studio.config import BENCHMARK_TIMEOUT_SECONDS, DEMO_REPORT, MAX_UPLOAD_BYTES, WEB_DIR
from eda_studio.contracts import TargetType
from eda_studio.data.schema import parse_task_type
from eda_studio.data.sources import read_csv_stream
from eda_studio.reporting.storage import write_report


@dataclass(frozen=True)
class UploadRequest:
    """Validated upload fields and raw optional benchmark settings."""

    csv_text: str
    target: str
    task_type: TargetType
    categorical: list[str]
    excluded: list[str]
    filename: str
    cv_splits: object
    tree_estimators: object


def _column_list(value: object, name: str) -> list[str]:
    """Validate an optional column list without accepting arbitrary coercions."""
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list of non-empty column names.")
    result: list[str] = []
    for item in cast(list[object], value):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{name} must be a list of non-empty column names.")
        result.append(item)
    return result


def _parse_upload(value: object) -> UploadRequest:
    """Convert untrusted JSON into the typed upload contract."""
    if not isinstance(value, dict):
        raise ValueError("The request body must be a JSON object.")
    request = cast(dict[str, object], value)
    csv_text = request.get("csv", "")
    if not isinstance(csv_text, str) or not csv_text.strip():
        raise ValueError("CSV content is empty.")
    target = request.get("target")
    task_type = request.get("task_type")
    if not isinstance(target, str) or not isinstance(task_type, str):
        raise ValueError("target and task_type must be strings.")
    target = target.strip()
    if not target:
        raise ValueError("Enter the target column name before analysing the CSV.")
    return UploadRequest(
        csv_text,
        target,
        parse_task_type(task_type.strip()),
        _column_list(request.get("categorical_features", []), "categorical_features"),
        _column_list(request.get("excluded_features", []), "excluded_features"),
        str(request.get("filename", "uploaded.csv")).replace("\\", "/").rsplit("/", 1)[-1],
        request.get("cv_splits", 5),
        request.get("tree_estimators", 200),
    )


def _bounded_integer(value: object, name: str, minimum: int, maximum: int) -> int:
    """Require an integer in the allowed resource range, excluding booleans."""
    if not isinstance(value, int) or isinstance(value, bool) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")
    return value


def _benchmark_command(
    request: UploadRequest,
    csv_path: Path,
    report_path: Path,
    benchmark_path: Path,
    cv_splits: int,
    tree_estimators: int,
) -> list[str]:
    """Construct the fixed Python worker argv, using equals syntax for scalar options."""
    command = [
        sys.executable,
        "-W",
        "error",
        "-m",
        "eda_studio.cli",
        "benchmark",
        f"--input={csv_path}",
        f"--source-name={request.filename}",
        f"--target={request.target}",
        f"--task={request.task_type}",
        f"--cv-splits={cv_splits}",
        f"--tree-estimators={tree_estimators}",
        f"--output={benchmark_path}",
        f"--report-output={report_path}",
    ]
    for option, values in (("--categorical", request.categorical), ("--exclude", request.excluded)):
        if values:
            # argparse treats leading dashes as switches for nargs='*'. Reject rather than
            # interpreting an untrusted column name as a CLI option.
            if any(value.startswith("-") for value in values):
                raise ValueError(
                    f"{option} column names cannot begin with a dash for CLI benchmarks."
                )
            command.extend([option, *values])
    return command


class DashboardHandler(BaseHTTPRequestHandler):
    """Local dashboard API and static resources."""

    report_path: Path
    benchmark_path: Path
    benchmark_lock: Lock
    server_version = f"EDA-Studio/{__version__}"
    timeout = 10.0  # Bound stalled socket I/O independently of benchmark execution.

    def _send(self, status: int, payload: bytes, content_type: str) -> None:
        """Send a response with local privacy and security headers."""
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
        )
        self.end_headers()
        self.wfile.write(payload)

    def _json(self, status: int, value: dict[str, Any]) -> None:
        """Serialize and send a strict JSON response."""
        body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _local_request(self) -> bool:
        """Accept only local Host and same-origin browser requests."""
        host = self.headers.get("Host", "")
        try:
            authority = urlparse("http://" + host)
            if (
                authority.username
                or authority.password
                or authority.path
                or authority.query
                or authority.fragment
            ):
                return False
            name = authority.hostname
            if name not in {"localhost", "127.0.0.1"}:
                return False
            server_address = self.server.server_address
            if not isinstance(server_address, tuple) or len(server_address) < 2:
                return False
            port = cast(tuple[object, ...], server_address)[1]
            if not isinstance(port, int) or authority.port not in {None, port}:
                return False
            origin = self.headers.get("Origin")
            return origin is None or origin == "http://" + host
        except ValueError:
            return False

    def do_GET(self) -> None:
        """Serve read-only API and packaged assets."""
        if not self._local_request():
            self._json(403, {"error": "Non-local request rejected."})
            return
        path = urlparse(self.path).path
        if path == "/api/health":
            self._json(200, {"status": "ok"})
            return
        if path == "/api/report":
            selected = self.report_path if self.report_path.is_file() else DEMO_REPORT
            if not selected.is_file():
                self._json(404, {"error": "No report found. Run eda-studio first."})
                return
            self._send(200, selected.read_bytes(), "application/json; charset=utf-8")
            return
        if path in ("/", "/index.html"):
            self._send(200, (WEB_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
            return
        if path in ("/styles.css", "/app.js"):
            filename, content_type = (
                ("styles.css", "text/css")
                if path == "/styles.css"
                else ("app.js", "text/javascript")
            )
            self._send(200, (WEB_DIR / filename).read_bytes(), content_type + "; charset=utf-8")
            return
        if path == "/favicon.ico":
            self.send_error(404)
            return
        self.send_error(404)

    def do_POST(self) -> None:
        """Validate and execute an explicitly requested local operation."""
        if not self._local_request():
            self._json(403, {"error": "Non-local request rejected."})
            return
        if self.headers.get_content_type() != "application/json" or self.headers.get(
            "Transfer-Encoding"
        ):
            self._json(415, {"error": "Expected a JSON request with Content-Length."})
            return
        path = urlparse(self.path).path
        if path not in {"/api/analyze", "/api/benchmark"}:
            self._json(404, {"error": "Unknown API endpoint."})
            return
        operation = "benchmark" if path == "/api/benchmark" else "analysis"
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                raise ValueError("Request body is empty.")
            if length > MAX_UPLOAD_BYTES:
                self._json(413, {"error": "CSV upload exceeds the 50 MB limit."})
                return
            request = _parse_upload(json.loads(self.rfile.read(length).decode("utf-8")))
            frame = read_csv_stream(StringIO(request.csv_text.lstrip("\ufeff")))
            if request.target not in frame.columns:
                raise ValueError(
                    f"Target {request.target!r} not found. Available columns: {list(frame.columns)}"
                )
            if operation == "analysis":
                self._analyze(frame, request)
            else:
                self._benchmark(request)
        except (
            UnicodeDecodeError,
            json.JSONDecodeError,
            pd.errors.ParserError,
            ValueError,
            TypeError,
        ) as exc:
            self._json(400, {"error": str(exc)})
        except Exception:  # transport boundary: fail operation, do not disclose internals
            self._json(
                500, {"error": f"{operation.capitalize()} failed. Run the CLI locally for details."}
            )

    def _analyze(self, frame: pd.DataFrame, request: UploadRequest) -> None:
        """Run descriptive diagnostics and serialize writes to shared storage."""
        with self.benchmark_lock:
            report = build_analysis_report(
                frame,
                request.target,
                request.task_type,
                categorical_features=request.categorical,
                excluded_features=request.excluded,
                source_name=request.filename,
                benchmark_path=self.benchmark_path,
            )
            write_report(report, self.report_path)
        self._json(200, {"status": "ok", "report": report})

    def _benchmark(self, request: UploadRequest) -> None:
        """Invoke the bounded benchmark worker with a fixed executable and no shell."""
        cv_splits = _bounded_integer(request.cv_splits, "cv_splits", 2, 10)
        tree_estimators = _bounded_integer(request.tree_estimators, "tree_estimators", 10, 1000)
        with self.benchmark_lock, TemporaryDirectory(prefix="eda-studio-benchmark-") as temp_dir:
            csv_path = Path(temp_dir) / "uploaded.csv"
            csv_path.write_text(request.csv_text, encoding="utf-8")
            command = _benchmark_command(
                request, csv_path, self.report_path, self.benchmark_path, cv_splits, tree_estimators
            )
            try:
                # Fixed current interpreter and module; validated values are passed as argv, never shell code.
                completed = subprocess.run(  # noqa: S603
                    command,
                    capture_output=True,
                    text=True,
                    timeout=BENCHMARK_TIMEOUT_SECONDS,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                self._json(504, {"error": "Benchmark exceeded the 30-minute execution limit."})
                return
            if completed.returncode != 0:
                self._json(
                    422, {"error": "Benchmark execution failed; run the CLI locally for details."}
                )
                return
            if not self.report_path.is_file():
                raise RuntimeError(
                    "Benchmark command finished but did not create the dashboard report."
                )
            report = json.loads(self.report_path.read_text(encoding="utf-8"))
            if not report.get("recommendation", {}).get("benchmark_available"):
                raise RuntimeError(
                    "Benchmark completed, but the results did not match the uploaded dataset configuration."
                )
        self._json(200, {"status": "ok", "report": report})

    def log_message(self, format: str, *args: object) -> None:
        """Write the standard local HTTP access log."""
        print(f"[web] {self.address_string()} - {format % args}")


def make_handler(report_path: Path, benchmark_path: Path) -> type[BaseHTTPRequestHandler]:
    """Compose an isolated handler class with its own artifact paths and lock."""
    report = report_path.resolve()
    benchmark = benchmark_path.resolve()

    class ConfiguredHandler(DashboardHandler):
        """Bind this server instance's storage and synchronization."""

        report_path = report
        benchmark_path = benchmark
        benchmark_lock = Lock()

    return ConfiguredHandler


def serve_dashboard(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    report_path: str | Path = "reports/latest/report.json",
    benchmark_path: str | Path = "reports/latest/benchmark.json",
    open_browser: bool = False,
) -> None:
    """Run the loopback-only server with software warnings treated as errors."""
    if host not in {"localhost", "127.0.0.1"}:
        raise ValueError("EDA Studio only supports loopback binding without authentication.")
    warnings.simplefilter("error")
    report = Path(report_path).resolve()
    benchmark = Path(benchmark_path).resolve()
    server = ThreadingHTTPServer((host, port), make_handler(report, benchmark))
    url = f"http://{host}:{port}/"
    print(f"Dashboard running at {url}")
    print(
        "Press Ctrl+C to stop. Uploaded CSV content is analysed locally and is not sent to a third party."
    )
    if open_browser:
        Thread(target=webbrowser.open, args=(url,), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard...")
    finally:
        server.server_close()


if __name__ == "__main__":
    serve_dashboard(open_browser=True)
