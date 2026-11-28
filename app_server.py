"""Small local HTTP server for the HTML report viewer and CSV upload API."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from typing import Any
from urllib.parse import urlparse
import webbrowser

import pandas as pd

from eda_studio import __version__
from reporting import build_analysis_report, write_report

ROOT = Path(__file__).resolve().parent


def make_handler(report_path: Path, benchmark_path: Path):
    # A single pair of report files is shared by this local server. Serialize
    # benchmark requests so two browser sessions cannot overwrite each other's
    # temporary benchmark artifacts while a run is in progress.
    benchmark_lock = Lock()

    class DashboardHandler(BaseHTTPRequestHandler):
        server_version = f"EDA-Studio/{__version__}"

        def _send(self, status: int, payload: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(payload)

        def _json(self, status: int, value: dict[str, Any]) -> None:
            body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self._send(status, body, "application/json; charset=utf-8")

        def do_GET(self) -> None:  # noqa: N802 - stdlib handler naming
            path = urlparse(self.path).path
            if path == "/api/health":
                self._json(200, {"status": "ok"})
                return
            if path == "/api/report":
                selected = report_path if report_path.is_file() else ROOT / "reports" / "demo_report.json"
                if not selected.is_file():
                    self._json(404, {"error": "No report found. Run run_analysis.py first."})
                    return
                self._send(200, selected.read_bytes(), "application/json; charset=utf-8")
                return
            if path in ("/", "/index.html"):
                self._send(200, (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
                return
            if path == "/favicon.ico":
                self.send_error(404)
                return
            self.send_error(404)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path not in {"/api/analyze", "/api/benchmark"}:
                self._json(404, {"error": "Unknown API endpoint."})
                return

            operation = "benchmark" if path == "/api/benchmark" else "analysis"
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    raise ValueError("Request body is empty.")
                if length > 50 * 1024 * 1024:
                    self._json(413, {"error": "CSV upload exceeds the 50 MB limit."})
                    return

                request = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(request, dict):
                    raise ValueError("The request body must be a JSON object.")
                csv_text = request.get("csv", "")
                if not isinstance(csv_text, str) or not csv_text.strip():
                    raise ValueError("CSV content is empty.")

                target = str(request.get("target", "")).strip()
                task_type = str(request.get("task_type", "")).strip()
                categorical = request.get("categorical_features") or []
                excluded = request.get("excluded_features") or []
                if not target:
                    raise ValueError("Enter the target column name before analysing the CSV.")
                if task_type not in {"classification", "regression"}:
                    raise ValueError("task_type must be 'classification' or 'regression'.")
                if not isinstance(categorical, list) or not all(isinstance(x, str) and x.strip() for x in categorical):
                    raise ValueError("categorical_features must be a list of non-empty column names.")
                if not isinstance(excluded, list) or not all(isinstance(x, str) and x.strip() for x in excluded):
                    raise ValueError("excluded_features must be a list of non-empty column names.")

                frame = pd.read_csv(StringIO(csv_text), low_memory=False)
                if target not in frame.columns:
                    raise ValueError(f"Target {target!r} not found. Available columns: {list(frame.columns)}")
                filename = str(request.get("filename", "uploaded.csv")).replace("\\", "/").rsplit("/", 1)[-1]

                if operation == "analysis":
                    report = build_analysis_report(
                        frame,
                        target,
                        task_type,
                        categorical_features=categorical,
                        excluded_features=excluded,
                        source_name=filename,
                        benchmark_path=benchmark_path,
                    )
                    write_report(report, report_path)
                    self._json(200, {"status": "ok", "report": report})
                    return

                # The dashboard's Benchmark button deliberately invokes the
                # project's CLI runner using the exact interpreter running the
                # server (normally the project's .venv Python via `uv run`).
                # The upload is written to a temporary CSV and removed when the
                # command exits; it is never retained as a project data file.
                cv_splits = int(request.get("cv_splits", 5))
                tree_estimators = int(request.get("tree_estimators", 200))
                if not 2 <= cv_splits <= 10:
                    raise ValueError("cv_splits must be between 2 and 10.")
                if not 10 <= tree_estimators <= 1000:
                    raise ValueError("tree_estimators must be between 10 and 1000.")

                with benchmark_lock:
                    with TemporaryDirectory(prefix="eda-studio-benchmark-") as temp_dir:
                        csv_path = Path(temp_dir) / "uploaded.csv"
                        csv_path.write_text(csv_text, encoding="utf-8")
                        command = [
                            sys.executable,
                            str(ROOT / "run_benchmarks.py"),
                            "--input", str(csv_path),
                            "--source-name", filename,
                            "--target", target,
                            "--task", task_type,
                            "--cv-splits", str(cv_splits),
                            "--tree-estimators", str(tree_estimators),
                            "--output", str(benchmark_path),
                            "--report-output", str(report_path),
                        ]
                        if categorical:
                            command.extend(["--categorical", *categorical])
                        if excluded:
                            command.extend(["--exclude", *excluded])

                        print(f"[benchmark] Running: {shlex.join(command)}")
                        try:
                            completed = subprocess.run(
                                command,
                                cwd=ROOT,
                                capture_output=True,
                                text=True,
                                timeout=1800,
                                check=False,
                            )
                        except subprocess.TimeoutExpired:
                            self._json(504, {"error": "Benchmark exceeded the 30-minute execution limit."})
                            return

                        if completed.stdout.strip():
                            print(completed.stdout.rstrip())
                        if completed.stderr.strip():
                            print(completed.stderr.rstrip())
                        if completed.returncode != 0:
                            detail = (completed.stderr or completed.stdout or "No error details were returned.").strip()
                            print(f"[benchmark] Failed with exit code {completed.returncode}: {detail[-6000:]}")
                            self._json(422, {
                                "error": f"Benchmark command failed (exit code {completed.returncode}): {detail[-6000:]}"
                            })
                            return

                        if not report_path.is_file():
                            raise RuntimeError("Benchmark command finished but did not create the dashboard report.")
                        report = json.loads(report_path.read_text(encoding="utf-8"))
                        if not report.get("recommendation", {}).get("benchmark_available"):
                            raise RuntimeError("Benchmark completed, but the results did not match the uploaded dataset configuration.")

                self._json(200, {"status": "ok", "report": report})
            except (UnicodeDecodeError, json.JSONDecodeError, pd.errors.ParserError, ValueError, TypeError) as exc:
                self._json(400, {"error": str(exc)})
            except Exception as exc:  # keep API errors inspectable without crashing the server
                self._json(500, {"error": f"{operation.capitalize()} failed: {type(exc).__name__}: {exc}"})

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[web] {self.address_string()} - {fmt % args}")

    return DashboardHandler


def serve_dashboard(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    report_path: str | Path = "reports/latest/report.json",
    benchmark_path: str | Path = "reports/latest/benchmark.json",
    open_browser: bool = False,
) -> None:
    report = Path(report_path).resolve()
    benchmark = Path(benchmark_path).resolve()
    server = ThreadingHTTPServer((host, port), make_handler(report, benchmark))
    url = f"http://{host}:{port}/"
    print(f"Dashboard running at {url}")
    print("Press Ctrl+C to stop. Uploaded CSV content is analysed locally and is not sent to a third party.")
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
