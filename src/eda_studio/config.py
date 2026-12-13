"""Local runtime paths and request/resource limits."""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
DEMO_DATA = PACKAGE_DIR / "resources" / "dataset_test.csv"
DEMO_REPORT = PACKAGE_DIR / "resources" / "demo_report.json"
WEB_DIR = PACKAGE_DIR / "web"
OUTPUT_DIR = Path("reports/latest")
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_HTTP_CONNECTIONS = 8
BENCHMARK_TIMEOUT_SECONDS = 1800
