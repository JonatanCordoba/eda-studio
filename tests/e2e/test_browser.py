"""Run the installed dashboard in a real Chromium browser."""

import os
from pathlib import Path
from threading import Thread

from playwright.sync_api import Route, expect, sync_playwright

from eda_studio.server import DashboardHTTPServer, make_handler


def test_browser_upload_diagnostics(tmp_path: Path) -> None:
    """Exercise diagnostics, benchmark retry and stale responses in Chromium."""
    server = DashboardHTTPServer(
        ("127.0.0.1", 8765), make_handler(tmp_path / "report.json", tmp_path / "benchmark.json")
    )
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    source = tmp_path / "synthetic.csv"
    rows = "".join(f"{value},{value * 2},{(value - 1) % 2}\n" for value in range(1, 9))
    source.write_text(
        "x,paired<em>literal</em>,target\n" + rows.replace("1,2,0\n", "inf,2,0\n"), encoding="utf-8"
    )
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
                page.add_init_script(
                    """globalThis.cspViolations = [];
                    document.addEventListener('securitypolicyviolation',
                        event => globalThis.cspViolations.push(event.violatedDirective));"""
                )
                page.goto(f"http://127.0.0.1:{server.server_port}/")
                assert page.evaluate("globalThis.crossOriginIsolated") is True
                expect(page.locator("#benchmarkBtn")).to_be_disabled()
                page.locator("#csvFile").set_input_files(str(source))
                page.locator("#loadDatasetBtn").click()
                page.locator("#targetInput").select_option("target")
                with page.expect_response(
                    lambda response: response.url.endswith("/api/analyze")
                ) as pending:
                    page.locator("#analyzeBtn").click()
                assert pending.value.ok
                assert pending.value.header_value("cross-origin-resource-policy") == "same-origin"
                assert (
                    pending.value.header_value("content-type") == "application/json; charset=utf-8"
                )
                assert pending.value.json()["report"]["meta"]["target"] == "target"
                assert (tmp_path / "report.json").is_file()
                assert not (tmp_path / "benchmark.json").exists()
                expect(page.locator("#describeTable")).to_contain_text("positive_infinity")
                expect(page.locator("#describeTable")).to_contain_text("paired<em>literal</em>")
                expect(page.locator("#describeTable em")).to_have_count(0)
                page.locator("#tabExplore").click()
                expect(page.locator("#distributionGrid")).to_contain_text("+∞ 1")
                expect(page.locator("#pairHeatmap .heatmap-diagonal").first).to_have_css(
                    "background-color", "rgb(51, 65, 85)"
                )
                expect(page.locator("#pairHeatmap [data-heatmap-alpha]").first).to_have_css(
                    "background-color", "rgba(56, 189, 248, 0.85)"
                )

                def reject_benchmark(route: Route) -> None:
                    """Return the same recoverable status as a busy local server."""
                    route.fulfill(status=503, json={"error": "Benchmark is busy."})

                page.route("**/api/benchmark", reject_benchmark)
                page.locator("#benchmarkBtn").click()
                expect(page.locator("#statusMessage")).to_have_text(
                    "Benchmark failed: Benchmark is busy."
                )
                assert not (tmp_path / "benchmark.json").exists()
                page.unroute("**/api/benchmark", reject_benchmark)

                with page.expect_response(
                    lambda response: response.url.endswith("/api/benchmark")
                ) as result:
                    page.locator("#benchmarkBtn").click()
                assert result.value.ok
                assert result.value.header_value("cross-origin-resource-policy") == "same-origin"
                assert (
                    result.value.header_value("content-type") == "application/json; charset=utf-8"
                )
                assert (
                    result.value.json()["report"]["meta"]["benchmark_match"] == "exact_experiment"
                )
                expect(page.locator("#statusMessage")).to_contain_text(
                    "Baseline benchmark complete"
                )
                assert (tmp_path / "benchmark.json").is_file()
                page.locator("#tabRecommend").click()
                expect(page.locator("#benchmarkResults svg")).to_be_visible()

                def revise_selection(route: Route) -> None:
                    """Change the selection after dispatch and allow the old response to arrive."""
                    page.locator("#categoricalInput").fill("x")
                    route.continue_()

                page.route("**/api/analyze", revise_selection)
                with page.expect_response(
                    lambda response: response.url.endswith("/api/analyze")
                ) as stale:
                    page.locator("#analyzeBtn").click()
                assert stale.value.ok
                expect(page.locator("#analyzeBtn")).to_be_enabled()
                expect(page.locator("#benchmarkBtn")).to_be_disabled()
                expect(page.locator("#statusMessage")).to_have_text(
                    "Run Python diagnostics for the current selection."
                )
                assert page.evaluate("globalThis.cspViolations") == []
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()
