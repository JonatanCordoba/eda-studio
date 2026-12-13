"""Small local HTTP server for the HTML report viewer and CSV upload API."""

from __future__ import annotations

import json
import subprocess
import sys
import warnings
import webbrowser
from contextlib import ExitStack
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from socket import socket
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore, Lock, Thread
from typing import Any, cast
from urllib.parse import urlparse

import pandas as pd

from eda_studio.application import build_analysis_report
from eda_studio.config import (
    BENCHMARK_TIMEOUT_SECONDS,
    DEMO_REPORT,
    MAX_HTTP_CONNECTIONS,
    MAX_UPLOAD_BYTES,
    WEB_DIR,
)
from eda_studio.contracts import TargetType
from eda_studio.data.schema import dataframe_signature, parse_task_type, typed_dataframe_signature
from eda_studio.data.sources import read_csv_stream
from eda_studio.reporting.storage import (
    decode_json,
    load_matching_benchmark,
    publish_report_pair,
    read_report_bytes,
    stage_report,
    write_report,
)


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


class DashboardHTTPServer(ThreadingHTTPServer):
    """Limit accepted connections before allocating handler threads."""

    def __init__(
        self, server_address: tuple[str, int], handler: type[BaseHTTPRequestHandler]
    ) -> None:
        """Create the listener and its connection budget."""
        self._connection_slots = BoundedSemaphore(MAX_HTTP_CONNECTIONS)
        super().__init__(server_address, handler)

    def process_request(
        self, request: socket | tuple[bytes, socket], client_address: tuple[str, int]
    ) -> None:
        """Close excess connections without creating a thread or waiting for a slot."""
        if not self._connection_slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._connection_slots.release()
            raise

    def handle_error(
        self, request: socket | tuple[bytes, socket], client_address: tuple[str, int]
    ) -> None:
        """Keep peer addresses, file paths and exception details out of transport diagnostics."""
        print("[web] handler failure", flush=True)

    def process_request_thread(
        self, request: socket | tuple[bytes, socket], client_address: tuple[str, int]
    ) -> None:
        """Return the connection slot after normal handling or a handler failure."""
        try:
            super().process_request_thread(request, client_address)
        except Exception:
            # The parent handles handler errors, but cleanup itself can fail.
            self.handle_error(request, client_address)
            self.shutdown_request(request)
        finally:
            self._connection_slots.release()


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


_PUBLIC_ROUTES = frozenset(
    {
        "/",
        "/index.html",
        "/styles.css",
        "/app.js",
        "/api/health",
        "/api/report",
        "/api/analyze",
        "/api/benchmark",
    }
)
_RESPONSE_CATEGORIES = {
    400: "validation",
    403: "forbidden",
    404: "missing",
    413: "too_large",
    415: "framing",
    422: "worker_failed",
    500: "server_failure",
    503: "unavailable",
    504: "worker_timeout",
}


class DashboardHandler(BaseHTTPRequestHandler):
    """Local dashboard API and static resources."""

    report_path: Path
    benchmark_path: Path
    benchmark_lock: Lock
    admission = "none"
    timeout = 10.0  # Bound stalled socket I/O independently of benchmark execution.

    def send_response(self, code: int, message: str | None = None) -> None:
        """Apply the dashboard's policy to normal and standard-library error responses."""
        # Preserve standard response logging and dates without the Server banner.
        self.log_request(code)
        self.send_response_only(code, message)
        self.send_header("Date", self.date_time_string())
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
        )

    def _send(self, status: int, payload: bytes, content_type: str) -> None:
        """Send a complete response with its media type and byte length."""
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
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
            contents = read_report_bytes(self.report_path)
            if contents is None:
                contents = read_report_bytes(DEMO_REPORT)
            if contents is None:
                self._json(404, {"error": "No report found. Run eda-studio first."})
                return
            self._send(200, contents, "application/json; charset=utf-8")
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
        if path == "/api" or path.startswith("/api/"):
            self._json(404, {"error": "Unknown API endpoint."})
            return
        self.send_error(404)

    def do_POST(self) -> None:
        """Validate and execute an explicitly requested local operation."""
        if not self._local_request():
            self._json(403, {"error": "Non-local request rejected."})
            return
        if self.headers.get_content_type() != "application/json" or self.headers.get_all(
            "Transfer-Encoding"
        ):
            self._json(415, {"error": "Expected a JSON request with Content-Length."})
            return
        path = urlparse(self.path).path
        if path not in {"/api/analyze", "/api/benchmark"}:
            self._json(404, {"error": "Unknown API endpoint."})
            return
        if not self.benchmark_lock.acquire(blocking=False):
            self.admission = "busy"
            self._json(503, {"error": "An analysis or benchmark is already in progress."})
            return
        self.admission = "admitted"
        operation = "benchmark" if path == "/api/benchmark" else "analysis"
        try:
            request = self._read_upload()
            if request is None:
                return
            frame = read_csv_stream(StringIO(request.csv_text.lstrip("\ufeff")))
            if request.target not in frame.columns:
                raise ValueError(
                    f"Target {request.target!r} not found. Available columns: {list(frame.columns)}"
                )
            if operation == "analysis":
                self._analyze(frame, request)
            else:
                self._benchmark(frame, request)
        except (
            UnicodeDecodeError,
            json.JSONDecodeError,
            pd.errors.ParserError,
            ValueError,
            TypeError,
            RecursionError,
        ) as exc:
            self._json(400, {"error": str(exc)})
        except Exception:  # transport boundary: fail operation, do not disclose internals
            self._json(
                500, {"error": f"{operation.capitalize()} failed. Run the CLI locally for details."}
            )
        finally:
            self.benchmark_lock.release()

    def _read_upload(self) -> UploadRequest | None:
        """Read one bounded JSON body after the operation has acquired its slot."""
        lengths = self.headers.get_all("Content-Length") or []
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal():
            raise ValueError("Expected one decimal Content-Length header.")
        length = int(lengths[0])
        if length == 0:
            raise ValueError("Request body is empty.")
        if length > MAX_UPLOAD_BYTES:
            self._json(413, {"error": "CSV upload exceeds the 50 MB limit."})
            return None
        body = self.rfile.read(length)
        if len(body) != length:
            raise ValueError("Incomplete request body.")
        return _parse_upload(decode_json(body.decode("utf-8")))

    def _analyze(self, frame: pd.DataFrame, request: UploadRequest) -> None:
        """Run descriptive diagnostics inside the admitted upload operation."""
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

    def _benchmark(self, frame: pd.DataFrame, request: UploadRequest) -> None:
        """Publish only an admitted worker's fresh and matching pair of artifacts."""
        cv_splits = _bounded_integer(request.cv_splits, "cv_splits", 2, 10)
        tree_estimators = _bounded_integer(request.tree_estimators, "tree_estimators", 10, 1000)
        with TemporaryDirectory(prefix="eda-studio-benchmark-") as temp_dir:
            directory = Path(temp_dir)
            csv_path = directory / "uploaded.csv"
            report_path = directory / "report.json"
            benchmark_path = directory / "benchmark.json"
            csv_path.write_text(request.csv_text, encoding="utf-8")
            command = _benchmark_command(
                request, csv_path, report_path, benchmark_path, cv_splits, tree_estimators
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
            if not report_path.is_file():
                raise RuntimeError(
                    "Benchmark command finished but did not create the dashboard report."
                )
            report = json.loads(report_path.read_text(encoding="utf-8"))
            signature = dataframe_signature(frame)
            benchmark = load_matching_benchmark(
                benchmark_path,
                signature,
                request.target,
                request.task_type,
                request.categorical,
                request.excluded,
                typed_data_signature=typed_dataframe_signature(frame, signature),
            )
            if (
                benchmark is None
                or report.get("benchmark") != benchmark
                or not report.get("recommendation", {}).get("benchmark_available")
            ):
                raise RuntimeError(
                    "Benchmark completed, but the results did not match the uploaded dataset configuration."
                )
            with ExitStack() as stages:
                staged_benchmark = stage_report(benchmark, self.benchmark_path, stages)
                staged_report = stage_report(report, self.report_path, stages)
                publish_report_pair(
                    staged_benchmark, self.benchmark_path, staged_report, self.report_path
                )
        self._json(200, {"status": "ok", "report": report})

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        """Record only fixed route categories and the actual per-request admission outcome."""
        method = self.command if self.command in {"GET", "POST", "HEAD"} else "other"
        path = getattr(self, "path", "").partition("?")[0]
        route = path if path in _PUBLIC_ROUTES else "other"
        status = int(code) if isinstance(code, int) else 0
        category = _RESPONSE_CATEGORIES.get(status, "response")
        print(f"[web] {method} {route} {status} {self.admission} {category}", flush=True)
        self.admission = "none"

    def log_message(self, format: str, *args: object) -> None:
        """Omit raw request lines and parser messages from standard-library error logging."""
        print("[web] transport error", flush=True)


def make_handler(report_path: Path, benchmark_path: Path) -> type[BaseHTTPRequestHandler]:
    """Compose an isolated handler class with its own artifact paths and lock."""
    report = report_path.resolve()
    benchmark = benchmark_path.resolve()
    if report == benchmark:
        raise ValueError("Benchmark and analysis report outputs must be different paths.")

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
    server = DashboardHTTPServer((host, port), make_handler(report, benchmark))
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
