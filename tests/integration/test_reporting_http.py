"""Regression tests for reporting http."""

import json
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.request import Request, urlopen

import pandas as pd

from eda_studio.application import build_analysis_report
from eda_studio.config import DEMO_DATA
from eda_studio.data.schema import dataframe_signature
from eda_studio.data.sources import read_dataset
from eda_studio.reporting.storage import write_report
from eda_studio.server import make_handler


def test_demo_report_contains_full_overview_distributions_and_associations() -> None:
    """Check demo report contains full overview distributions and associations."""
    frame = read_dataset(DEMO_DATA)
    report = build_analysis_report(
        frame, "churn", "classification", source_name="dataset_test.csv", benchmark_path=None
    )

    assert report["meta"]["rows"] == len(frame)
    assert report["meta"]["columns"] == len(frame.columns)
    assert len(report["overview"]["head"]) == 5
    assert {row["feature"] for row in report["overview"]["schema"]} == set(frame.columns)
    assert all("dtype" in row and "missing" in row for row in report["overview"]["schema"])
    assert {row["Feature"] for row in report["overview"]["describe"]} == set(frame.columns)
    assert {row["feature"] for row in report["distributions"]} == set(frame.columns)
    assert report["associations"]["feature_target"]
    assert report["associations"]["feature_feature"]
    assert report["recommendation"]["analysis_mode"].startswith("Diagnostics only")
    assert report["recommendation"]["benchmark_available"] is False


def test_regression_report_and_json_round_trip(tmp_path: Path) -> None:
    """Check regression report and json round trip."""
    frame = read_dataset(DEMO_DATA)
    report = build_analysis_report(frame, "revenue", "regression", benchmark_path=None)
    assert report["meta"]["task_type"] == "regression"
    target_distribution = next(
        row for row in report["distributions"] if row["feature"] == "revenue"
    )
    assert target_distribution["kind"] == "numeric"
    assert "iqr_outlier_count" in target_distribution["box"]
    assert "skewness" in target_distribution["box"]
    output = write_report(report, tmp_path / "report.json")
    loaded = json.loads(output.read_text(encoding="utf-8"))
    assert loaded["meta"]["target"] == "revenue"


def test_compatible_benchmark_without_scores_has_no_cv_leader(tmp_path: Path) -> None:
    """Preserve an attached failed-fold artifact without claiming model performance."""
    frame = read_dataset(DEMO_DATA)
    benchmark = {
        "data_signature": dataframe_signature(frame),
        "target": "revenue",
        "target_type": "regression",
        "scores": [{"Model": "Ridge", "Mean RMSE": None, "Failed Folds": 5}],
        "summary": {"primary_metric": "Mean RMSE", "cv_splits": 5},
    }
    path = write_report(benchmark, tmp_path / "benchmark.json")
    report = build_analysis_report(frame, "revenue", "regression", benchmark_path=path)
    assert report["meta"]["benchmark_match"] == "compatible_history"
    assert report["benchmark"] == benchmark
    assert report["recommendation"]["benchmark_available"] is True
    assert report["recommendation"]["existing_cv_leader"] is None


def test_benchmark_is_attached_only_when_signature_target_and_task_match(tmp_path: Path) -> None:
    """Check benchmark is attached only when signature target and task match."""
    frame = read_dataset(DEMO_DATA)
    benchmark = {
        "data_signature": dataframe_signature(frame),
        "target": "churn",
        "target_type": "classification",
        "scores": [{"Model": "LogisticRegression", "Mean Balanced Accuracy": 0.71}],
        "summary": {
            "primary_metric": "Mean Balanced Accuracy",
            "cv": "StratifiedKFold",
            "cv_splits": 5,
        },
    }
    path = tmp_path / "benchmark.json"
    path.write_text(json.dumps(benchmark), encoding="utf-8")
    matched = build_analysis_report(frame, "churn", "classification", benchmark_path=path)
    assert matched["recommendation"]["benchmark_available"] is True
    assert matched["meta"]["benchmark_match"] == "compatible_history"
    assert matched["recommendation"]["existing_cv_leader"]["model"] == "LogisticRegression"
    stale = build_analysis_report(frame, "revenue", "regression", benchmark_path=path)
    assert stale["recommendation"]["benchmark_available"] is False
    # The same data/target/task with different dtype overrides must not reuse a stale benchmark.
    mismatch = build_analysis_report(
        frame,
        "churn",
        "classification",
        categorical_features=["income_signal"],
        benchmark_path=path,
    )
    assert mismatch["recommendation"]["benchmark_available"] is False


def test_local_upload_endpoint_generates_python_report(tmp_path: Path) -> None:
    """Check local upload endpoint generates python report."""
    report_path = tmp_path / "latest" / "report.json"
    benchmark_path = tmp_path / "latest" / "benchmark.json"
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(report_path, benchmark_path))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        csv = "x,group,target\n1,a,0\n2,b,1\n3,a,0\n4,b,1\n5,a,0\n6,b,1\n"
        payload = json.dumps(
            {
                "csv": csv,
                "filename": "upload.csv",
                "target": "target",
                "task_type": "classification",
                "categorical_features": ["group"],
                "excluded_features": ["x"],
            }
        ).encode("utf-8")
        request = Request(
            f"http://127.0.0.1:{server.server_port}/api/analyze",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=15) as response:  # noqa: S310 - fixed loopback HTTP URL
            body = json.loads(response.read().decode("utf-8"))
        assert body["status"] == "ok"
        assert report_path.is_file()
        assert body["report"]["meta"]["source_name"] == "upload.csv"
        assert body["report"]["meta"]["features"] == ["group"]
        assert body["report"]["meta"]["excluded_features"] == ["x"]
        with urlopen(f"http://127.0.0.1:{server.server_port}/", timeout=10) as page:
            assert page.headers.get_content_type() == "text/html"
            assert b"EDA Studio" in page.read()
        with urlopen(f"http://127.0.0.1:{server.server_port}/api/report", timeout=10) as saved:
            persisted = json.loads(saved.read().decode("utf-8"))
        assert persisted["meta"]["target"] == "target"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_excluded_columns_stay_in_eda_but_are_not_model_features() -> None:
    """Check excluded columns stay in eda but are not model features."""
    frame = read_dataset(DEMO_DATA)
    report = build_analysis_report(
        frame, "churn", "classification", excluded_features=["account_code"], benchmark_path=None
    )
    assert "account_code" in [row["feature"] for row in report["overview"]["schema"]]
    assert "account_code" in [row["feature"] for row in report["distributions"]]
    assert "account_code" not in report["meta"]["features"]
    account_schema = next(
        row for row in report["overview"]["schema"] if row["feature"] == "account_code"
    )
    assert account_schema["role"] == "Excluded from feature analysis"
    assert "account_code" not in [
        row["Feature"] for row in report["associations"]["feature_target"]
    ]


def test_numeric_categorical_override_uses_category_distribution_and_role() -> None:
    """Check numeric categorical override uses category distribution and role."""
    frame = pd.DataFrame(
        {
            "postal_code": [100, 100, 200, 300, 200, 100],
            "amount": [10.0, 12.0, 11.0, 14.0, 9.0, 13.0],
            "target": [0, 1, 0, 1, 0, 1],
        }
    )
    report = build_analysis_report(
        frame,
        "target",
        "classification",
        categorical_features=["postal_code"],
        benchmark_path=None,
    )
    schema = next(row for row in report["overview"]["schema"] if row["feature"] == "postal_code")
    distribution = next(row for row in report["distributions"] if row["feature"] == "postal_code")
    assert schema["dtype"] == "int64"
    assert schema["role"] == "Categorical feature (override)"
    assert distribution["kind"] == "categorical"
    assert {row["category"] for row in distribution["categories"]} == {"100", "200", "300"}


def test_benchmark_endpoint_executes_runner_and_refreshes_matching_report(tmp_path: Path) -> None:
    """Check benchmark endpoint executes runner and refreshes matching report."""
    report_path = tmp_path / "latest" / "report.json"
    benchmark_path = tmp_path / "latest" / "benchmark.json"
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(report_path, benchmark_path))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        rows = [f"{i},{'a' if i % 2 else 'b'},{i % 2}" for i in range(40)]
        csv = "value,segment,target\n" + "\n".join(rows) + "\n"
        payload = json.dumps(
            {
                "csv": csv,
                "filename": "small-upload.csv",
                "target": "target",
                "task_type": "classification",
                "categorical_features": ["segment"],
                "excluded_features": [],
                "cv_splits": 2,
                "tree_estimators": 10,
            }
        ).encode("utf-8")
        request = Request(
            f"http://127.0.0.1:{server.server_port}/api/benchmark",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=90) as response:  # noqa: S310 - fixed loopback HTTP URL
            body = json.loads(response.read().decode("utf-8"))
        assert body["status"] == "ok"
        assert body["report"]["meta"]["source_name"] == "small-upload.csv"
        assert body["report"]["recommendation"]["benchmark_available"] is True
        assert benchmark_path.is_file()
        assert report_path.is_file()
        saved_benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
        assert saved_benchmark["target"] == "target"
        assert saved_benchmark["categorical_features"] == ["segment"]
        assert len(saved_benchmark["scores"]) >= 2
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
