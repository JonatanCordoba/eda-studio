"""Exercise a real dashboard CLI in a disposable directory and record synthetic traffic."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright

URL = "http://127.0.0.1:8765/"


def exercise(source: Path, har: Path) -> None:
    """Require browser rendering, diagnostics and an explicitly requested matching benchmark."""
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch()
        try:
            print("Chromium", browser.version)
            context = browser.new_context(
                record_har_path=har, record_har_content="embed", service_workers="block"
            )
            page = context.new_page()
            page.set_default_timeout(90000)
            with page.expect_response(URL + "api/report") as initial:
                page.goto(URL)
            if not initial.value.ok or not page.evaluate("crossOriginIsolated"):
                raise RuntimeError("Initial report or cross-origin isolation failed")
            expect(page.locator("#describeTable")).to_contain_text("positive_infinity")
            if page.evaluate("fetch('/api/health').then(r => r.json())") != {"status": "ok"}:
                raise RuntimeError("Unhealthy dashboard")
            page.locator("#csvFile").set_input_files(source)
            page.locator("#loadDatasetBtn").click()
            page.locator("#targetInput").select_option("target")
            with page.expect_response(URL + "api/analyze") as analysis:
                page.locator("#analyzeBtn").click()
            if (
                not analysis.value.ok
                or analysis.value.json()["report"]["meta"]["target"] != "target"
            ):
                raise RuntimeError("Dashboard analysis failed")
            with page.expect_response(URL + "api/benchmark") as benchmark:
                page.locator("#benchmarkBtn").click()
            report = benchmark.value.json()["report"]
            scores = report["benchmark"]["scores"]
            if (
                not benchmark.value.ok
                or report["meta"]["benchmark_match"] != "exact_experiment"
                or not scores
                or any(row["Failed Folds"] != 0 for row in scores)
            ):
                raise RuntimeError("Missing or unsuccessful benchmark")
            expect(page.locator("#statusMessage")).to_contain_text("Baseline benchmark complete")
            expect(page.locator("#benchmarkResults svg")).to_be_visible()
            context.close()
            print("Report rendered, healthy, diagnostics and exact benchmark verified", len(scores))
        finally:
            browser.close()


def smoke(cli: Path, har: Path, *, explicit: bool) -> None:
    """Wait for this child to bind the fixed port before visiting it, then reap its group."""
    if har.exists() or har.is_symlink():
        raise FileExistsError(har)
    with TemporaryDirectory() as temp:
        root = Path(temp)
        source = root / "synthetic.csv"
        source.write_text(
            "x,paired,target\n" + "".join(f"{i},{2 * i},{i % 2}\n" for i in range(1, 21)),
            encoding="utf-8",
        )
        command = [
            str(cli.resolve(strict=True)),
            "--serve",
            "--input",
            source.name,
            "--target",
            "target",
            "--output",
            "report.json",
        ]
        if explicit:
            command.extend(["--host", "127.0.0.1", "--port", "8765"])
        output = root / "server.log"
        with (
            output.open("xb") as log,
            subprocess.Popen(  # noqa: S603
                command,
                cwd=root,
                start_new_session=True,
                stdout=log,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            ) as child,
        ):
            try:
                deadline = time.monotonic() + 60
                while f"Dashboard running at {URL}" not in output.read_text().splitlines():
                    if child.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError("CLI failed to bind the required listener")
                    time.sleep(0.2)
                print("Bound", child.pid, command, URL)
                exercise(source, har)
                if child.poll() is not None or not (root / "benchmark.json").is_file():
                    raise RuntimeError("CLI did not publish the browser benchmark")
                if (
                    json.loads((root / "report.json").read_bytes())["meta"]["benchmark_match"]
                    != "exact_experiment"
                ):
                    raise RuntimeError("Published report mismatch")
            finally:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGINT)
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
                print("CLI exited", child.pid, child.returncode)
            if child.returncode:
                raise RuntimeError("Unclean CLI shutdown")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli", type=Path)
    parser.add_argument("har", type=Path)
    parser.add_argument("--explicit", action="store_true")
    args = parser.parse_args()
    smoke(args.cli, args.har, explicit=args.explicit)
