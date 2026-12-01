"""Run the installed dashboard in a real Chromium browser."""

import os
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from playwright.sync_api import expect, sync_playwright

from eda_studio.server import make_handler


def test_browser_upload_diagnostics(tmp_path: Path) -> None:
    """Use real upload controls and verify the Python-generated report renders."""
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), make_handler(tmp_path / "report.json", tmp_path / "benchmark.json")
    )
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    source = tmp_path / "synthetic.csv"
    source.write_text("x,target\n1,0\n2,1\n3,0\n4,1\n5,0\n6,1\n7,0\n8,1\n", encoding="utf-8")
    try:
        with sync_playwright() as playwright:
            # CI uses the pinned browser; developers can explicitly select a local installation.
            executable = os.environ.get("EDA_STUDIO_CHROMIUM_EXECUTABLE")
            if executable is not None:
                path = Path(executable)
                if not path.is_absolute() or not path.is_file() or not os.access(path, os.X_OK):
                    raise ValueError(
                        "EDA_STUDIO_CHROMIUM_EXECUTABLE must be an absolute executable path."
                    )
            browser = playwright.chromium.launch(executable_path=executable)
            try:
                page = browser.new_page()
                page.goto(f"http://127.0.0.1:{server.server_port}/")
                expect(page.locator("#benchmarkBtn")).to_be_disabled()
                page.locator("#csvFile").set_input_files(str(source))
                page.locator("#loadDatasetBtn").click()
                page.locator("#targetInput").select_option("target")
                with page.expect_response(
                    lambda response: response.url.endswith("/api/analyze")
                ) as pending:
                    page.locator("#analyzeBtn").click()
                assert pending.value.ok
                assert pending.value.json()["report"]["meta"]["target"] == "target"
                assert (tmp_path / "report.json").is_file()
                assert not (tmp_path / "benchmark.json").exists()
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
