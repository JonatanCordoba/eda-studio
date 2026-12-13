"""Regression tests for reporting http."""

import glob
import json
import os
import resource
import signal
from contextlib import ExitStack
from fcntl import LOCK_EX, LOCK_NB
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import BinaryIO
from urllib.request import Request, urlopen

import pandas as pd
import pytest

from eda_studio.application import build_analysis_report
from eda_studio.config import DEMO_DATA, DEMO_REPORT
from eda_studio.data.schema import dataframe_signature
from eda_studio.data.sources import read_dataset
from eda_studio.reporting import storage
from eda_studio.reporting.storage import (
    benchmark_experiment_id,
    decode_json,
    load_matching_benchmark,
    publish_report_pair,
    read_report_bytes,
    stage_report,
    write_report,
)
from eda_studio.server import make_handler


@pytest.mark.parametrize("previous", [False, True])
@pytest.mark.parametrize("interrupt_at", ["benchmark", "analysis", "commit"])
def test_interrupted_pair_publication_has_a_consistent_readable_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, previous: bool, interrupt_at: str
) -> None:
    """Retain the previous pair until commit and preserve the new pair after commit."""
    benchmark = tmp_path / "results" / "benchmark.json"
    analysis = tmp_path / "dashboard" / "analysis.json"
    original: dict[str, object] = {
        "data_signature": "sample",
        "target": "target",
        "target_type": "classification",
        "scores": [{"Model": "Baseline", "Mean Balanced Accuracy": 0.5}],
        "summary": {},
    }
    updated = original | {"scores": [{"Model": "Baseline", "Mean Balanced Accuracy": 0.75}]}
    if previous:
        write_report(original, benchmark)
        write_report({"benchmark": original}, analysis)

    replace = Path.replace
    interrupted = {"benchmark": benchmark.name, "analysis": analysis.name, "commit": "committed"}

    def interrupt_publication(payload: dict[str, object], phase: str) -> None:
        """Interrupt publication immediately after a staged artifact is replaced."""

        def replace_then_interrupt(path: Path, destination: Path) -> Path:
            """Simulate termination immediately after the selected atomic rename."""
            result = replace(path, destination)
            if destination.name == interrupted[phase]:
                raise InterruptedError("benchmark publication interrupted")
            return result

        with monkeypatch.context() as injected, ExitStack() as stages:
            staged_benchmark = stage_report(payload, benchmark, stages)
            staged_analysis = stage_report({"benchmark": payload}, analysis, stages)
            injected.setattr(Path, "replace", replace_then_interrupt)
            with pytest.raises(InterruptedError, match="publication interrupted"):
                publish_report_pair(staged_benchmark, benchmark, staged_analysis, analysis)

    interrupt_publication(updated, interrupt_at)
    # The raw export was replaced before the interruption. Application readers
    # see the previous generation unless the transaction marker was published.
    assert json.loads(benchmark.read_bytes()) == updated
    expected = updated if interrupt_at == "commit" else original if previous else None
    assert (
        load_matching_benchmark(benchmark, "sample", "target", "classification", [], []) == expected
    )
    body = read_report_bytes(analysis)
    if expected is None:
        assert body is None
    else:
        assert body is not None
        assert json.loads(body) == {"benchmark": expected}

    with ThreadingHTTPServer(("127.0.0.1", 0), make_handler(analysis, benchmark)) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(
                f"http://127.0.0.1:{server.server_port}/api/report", timeout=10
            ) as response:
                assert response.read() == (DEMO_REPORT.read_bytes() if body is None else body)
        finally:
            server.shutdown()
            thread.join(timeout=3)

    retry = original | {"scores": [{"Model": "Baseline", "Mean Balanced Accuracy": 0.9}]}
    interrupt_publication(retry, "benchmark")
    assert (
        load_matching_benchmark(benchmark, "sample", "target", "classification", [], []) == expected
    )
    assert read_report_bytes(analysis) == body

    with ExitStack() as stages:
        staged_benchmark = stage_report(updated, benchmark, stages)
        staged_analysis = stage_report({"benchmark": updated}, analysis, stages)
        publish_report_pair(staged_benchmark, benchmark, staged_analysis, analysis)
    assert (
        load_matching_benchmark(benchmark, "sample", "target", "classification", [], []) == updated
    )
    assert json.loads(analysis.read_bytes()) == {"benchmark": updated}
    assert not list(tmp_path.rglob("*.pending"))


def test_benchmark_transaction_rejects_aliased_outputs(tmp_path: Path) -> None:
    """A paired publication must never replace one destination twice."""
    path = tmp_path / "benchmark.json"
    alias = tmp_path / "report.json"
    alias.symlink_to(path)
    with pytest.raises(
        ValueError, match=r"^Benchmark and analysis report outputs must be different paths\.$"
    ):
        publish_report_pair(path, path, alias, alias)


def test_read_report_detects_first_writer_arriving_mid_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Re-read under the persistent lock when the first writer races a legacy read."""
    report = tmp_path / "report.json"
    report.write_bytes(b"old")
    read_bytes = Path.read_bytes

    def read_during_write(path: Path) -> bytes:
        """Return the legacy bytes after a racing writer has published a replacement."""
        contents = read_bytes(path)
        if path == report and contents == b"old":
            write_report({"new": True}, report)
        return contents

    monkeypatch.setattr(Path, "read_bytes", read_during_write)
    body = read_report_bytes(report)
    assert body is not None and json.loads(body) == {"new": True}


def test_report_reader_only_opens_regular_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ignore non-regular paths and recover if an observed report disappears."""
    report = tmp_path / "report.json"
    os.mkfifo(report)
    existing = tmp_path / "regular.json"
    existing.write_bytes(b"original")

    def disappear(path: Path) -> bytes:
        """Represent a regular report that vanished between stat and open."""
        assert path == existing
        raise FileNotFoundError(path)

    monkeypatch.setattr(Path, "read_bytes", disappear)
    assert read_report_bytes(report) is None
    assert read_report_bytes(existing) is None


@pytest.mark.parametrize(
    "journal",
    [
        "[]",
        '{"previous":null,"marker":null}',
        '{"previous":1,"marker":"/commit"}',
        '{"marker":"/commit"}',
    ],
)
def test_invalid_publication_journal_cannot_attach_a_benchmark(
    tmp_path: Path, journal: str
) -> None:
    """Prevent an unreadable transaction record from exposing unverified results."""
    benchmark = write_report({"new": True}, tmp_path / "benchmark.json")
    lock = next(tmp_path.glob("*.lock"))
    lock.with_suffix(".pending").write_text(journal, encoding="utf-8")
    with pytest.raises(ValueError, match="^Invalid report transaction journal$"):
        read_report_bytes(benchmark)
    assert load_matching_benchmark(benchmark, "sample", "target", "classification", [], []) is None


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
    signature = dataframe_signature(frame)
    assert load_matching_benchmark(path, signature, "revenue", "classification", [], []) is None
    assert load_matching_benchmark(path, signature, "churn", "regression", [], []) is None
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
    server = ThreadingHTTPServer(("127.0.0.1", 8765), make_handler(report_path, benchmark_path))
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
    server = ThreadingHTTPServer(("127.0.0.1", 8765), make_handler(report_path, benchmark_path))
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


@pytest.mark.usefixtures("ascii_text_default")
def test_stage_is_local_utf8_and_removed_on_abandonment(tmp_path: Path) -> None:
    """Keep staged Unicode output on the destination filesystem and clean up on exit."""
    destination = tmp_path / "nested" / "report.json"
    destination.parent.mkdir()
    destination.write_bytes(b"previous")
    with ExitStack() as stages:
        staged = stage_report({"label": "café"}, destination, stages)
        assert staged.parent.parent == destination.parent
        assert staged.read_bytes() == '{\n  "label": "café"\n}'.encode()
        assert destination.read_bytes() == b"previous"
    assert not staged.parent.exists()
    assert destination.read_bytes() == b"previous"
    with ExitStack() as stages, pytest.raises(ValueError, match="JSON"):
        stage_report({"invalid": float("nan")}, destination, stages)
    assert destination.read_bytes() == b"previous"


@pytest.mark.parametrize("committed", [False, True])
def test_interrupted_pair_survives_directory_sync_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, committed: bool
) -> None:
    """Expose the correct generation when a directory sync fails around publication."""
    import stat

    benchmark = write_report({"version": 1}, tmp_path / "scores" / "benchmark.json")
    report = write_report({"version": 1}, tmp_path / "view" / "report.json")
    sync = os.fsync
    failed = False

    def fail_at_boundary(fd: int) -> None:
        """Inject a single directory flush failure after both destination renames."""
        nonlocal failed
        if stat.S_ISDIR(os.fstat(fd).st_mode) and not failed:
            published = all(json.loads(p.read_bytes())["version"] == 2 for p in (benchmark, report))
            if published and bool(list(tmp_path.rglob("committed"))) == committed:
                failed = True
                raise OSError("directory sync failed")
        sync(fd)

    with ExitStack() as stages, monkeypatch.context() as patch:
        left = stage_report({"version": 2}, benchmark, stages)
        right = stage_report({"version": 2}, report, stages)
        patch.setattr(os, "fsync", fail_at_boundary)
        with pytest.raises(OSError, match="directory sync failed"):
            publish_report_pair(left, benchmark, right, report)
    assert failed
    for path in (benchmark, report):
        body = read_report_bytes(path)
        assert body is not None and json.loads(body) == {"version": 2 if committed else 1}
        write_report({"version": 3}, path)
        assert read_report_bytes(path) == path.read_bytes()
        assert json.loads(path.read_bytes()) == {"version": 3}
    assert not list(tmp_path.rglob("*.pending"))


@pytest.mark.parametrize(
    ("token", "reason"),
    [
        ('{"nested":{"score":0,"score":1}}', "Duplicate JSON object key"),
        ('{"score":1e999}', "Nonfinite JSON number"),
        ('{"score":NaN}', "Unsupported JSON constant: NaN"),
        ('{"score":-Infinity}', "Unsupported JSON constant: -Infinity"),
    ],
)
def test_report_decoder_identifies_invalid_evidence(token: str, reason: str) -> None:
    """Distinguish ambiguous keys, overflow and nonstandard numeric constants."""
    with pytest.raises(ValueError) as error:
        decode_json(token)
    assert str(error.value) == reason


def test_experiment_identity_requires_canonical_finite_json() -> None:
    """Ignore key ordering but refuse to fingerprint nonportable numeric parameters."""
    identity = benchmark_experiment_id({"design": {"alpha": 0.0, "depth": 3}, "target": "cost"})
    assert identity == benchmark_experiment_id(
        {"target": "cost", "design": {"depth": 3, "alpha": 0.0}}
    )
    with pytest.raises(ValueError, match="JSON"):
        benchmark_experiment_id({"design": {"alpha": float("inf")}, "target": "cost"})


def test_corrupt_rollback_snapshot_blocks_reads_and_replacement(tmp_path: Path) -> None:
    """Reject malformed encoded rollback bytes even if permissive decoding yields valid JSON."""
    report = write_report({"generation": 2}, tmp_path / "report.json")
    before = report.read_bytes()
    journal = next(tmp_path.glob("*.lock")).with_suffix(".pending")
    # Removing the stray punctuation would silently turn this into an empty JSON object.
    record = json.dumps({"previous": "!e30=", "marker": str(tmp_path / "uncommitted")})
    journal.write_text(record, encoding="utf-8")
    with pytest.raises(ValueError):
        read_report_bytes(report)
    with pytest.raises(ValueError):
        write_report({"generation": 3}, report)
    assert report.read_bytes() == before
    assert journal.read_text(encoding="utf-8") == record


def test_pair_journals_use_local_private_atomic_replacements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep rollback data private and rename each journal on its destination filesystem."""
    benchmark = write_report({"generation": 1}, tmp_path / "deep" / "scores" / "benchmark.json")
    report = write_report({"generation": 1}, tmp_path / "other" / "dashboard" / "report.json")
    replace = Path.replace
    parents: set[Path] = set()

    def check_journal(path: Path, destination: Path) -> Path:
        """Inspect each staged rollback file immediately before its atomic rename."""
        if destination.suffix == ".pending":
            assert path.stat().st_dev == destination.parent.stat().st_dev
            assert path.is_relative_to(destination.parent)
            assert path.stat().st_mode & 0o777 == 0o600
            parents.add(destination.parent)
        return replace(path, destination)

    monkeypatch.setattr(Path, "replace", check_journal)
    with ExitStack() as stages:
        left = stage_report({"generation": 2}, benchmark, stages)
        right = stage_report({"generation": 2}, report, stages)
        publish_report_pair(left, benchmark, right, report)
    assert parents == {benchmark.parent, report.parent}
    assert not list(tmp_path.rglob("*.pending"))


@pytest.mark.parametrize("nested", [False, True])
def test_publication_locks_ignore_relative_path_spelling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nested: bool
) -> None:
    """Keep the same acquisition order for writers that name the same destinations differently."""
    benchmark = write_report({"generation": 0}, tmp_path / "z-model" / "benchmark.json")
    parent = tmp_path / "a-dashboard"
    if nested:
        # A child directory can sort between two suffixes of the same lock stem.
        # Writers must agree on the order of the actual lock paths across versions.
        (lock,) = benchmark.parent.glob("*.lock")
        parent = lock.with_suffix(".a")
    analysis = write_report({"generation": 0}, parent / "analysis.json")
    monkeypatch.chdir(tmp_path)
    real_flock = storage.flock
    acquired: list[Path] = []

    def record_lock(handle: BinaryIO, operation: int) -> None:
        """Record lock identities while exercising real flock and publication."""
        if operation == LOCK_EX:
            path = handle.name
            assert isinstance(path, str)
            acquired.append(Path(path).resolve())
        real_flock(handle, operation)

    monkeypatch.setattr(storage, "flock", record_lock)
    orders: list[tuple[Path, ...]] = []
    for generation, (bench_path, report_path) in enumerate(
        [(benchmark, analysis.relative_to(tmp_path)), (benchmark.relative_to(tmp_path), analysis)],
        1,
    ):
        with ExitStack() as stages:
            left = stage_report({"generation": generation}, bench_path, stages)
            right = stage_report({"generation": generation}, report_path, stages)
            publish_report_pair(left, bench_path, right, report_path)
        orders.append(tuple(acquired))
        acquired.clear()
        for destination in (benchmark, analysis):
            assert json.loads(destination.read_bytes()) == {"generation": generation}

    assert orders[0] == orders[1] == tuple(sorted(orders[0]))
    assert len(orders[0]) == 2
    assert {path.parent for path in orders[0]} == {benchmark.parent, analysis.parent}


def test_directory_sync_rejects_a_regular_file(tmp_path: Path) -> None:
    """Enforce directory-only synchronization for publication and recovery."""
    path = tmp_path / "regular"
    path.write_bytes(b"preserve")
    # This test verifies the directory descriptor boundary shared by both operations.
    with pytest.raises(NotADirectoryError):
        storage._sync_directory(path)  # pyright: ignore[reportPrivateUsage]
    assert path.read_bytes() == b"preserve"


def test_mixed_nominal_dataset_attaches_existing_benchmark_history(tmp_path: Path) -> None:
    """Keep the saved signature for a mixed object predictor with a missing value."""
    frame = pd.DataFrame(
        {
            "label": pd.Series([1, 1.0, "1", True, None, "x"], dtype=object),
            "target": [0, 1, 0, 1, 0, 1],
        }
    )
    history = {
        # Signature persisted by the prior compatible-history report format on the pinned runtime.
        "data_signature": "4f359bfe8d20c295f9b6a6f0f11c9827ab6cc74cc1ea70ab9fa4e8a78961e4ce",
        "target": "target",
        "target_type": "classification",
        "scores": [{"Model": "DummyClassifier", "Mean Balanced Accuracy": 0.5}],
        "summary": {"primary_metric": "Mean Balanced Accuracy"},
    }
    path = write_report(history, tmp_path / "historical-benchmark.json")
    report = build_analysis_report(frame, "target", "classification", benchmark_path=path)
    assert report["meta"]["benchmark_match"] == "compatible_history"
    assert report["benchmark"] == history


def test_report_rejects_loss_of_a_column_during_json_conversion() -> None:
    """Reject a truncated record when pandas encodes two distinct names as the same key."""
    frame = pd.DataFrame({"a": range(8), "a\x00suffix": range(8, 16), "target": [0, 1] * 4})
    with pytest.raises(ValueError):
        build_analysis_report(frame, "target", "classification", benchmark_path=None)


def test_report_preserves_distinct_unicode_column_names() -> None:
    """Keep Kelvin sign and Latin K distinct even though Python normalizes identifiers."""
    frame = pd.DataFrame({"K": range(8), "\N{KELVIN SIGN}": range(8, 16), "target": [0, 1] * 4})
    report = build_analysis_report(frame, "target", "classification", benchmark_path=None)
    assert report["overview"]["head"][0] == {"K": 0, "\N{KELVIN SIGN}": 8, "target": 0}


@pytest.fixture
def uncontended_publication(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail immediately if a single writer tries to acquire the same exclusive lock twice."""
    lock = storage.flock

    def acquire(handle: BinaryIO, operation: int) -> None:
        """Use the real filesystem lock with immediate contention reporting."""
        lock(handle, operation | LOCK_NB)

    monkeypatch.setattr(storage, "flock", acquire)


@pytest.mark.usefixtures("uncontended_publication")
def test_pair_publication_directory_exposes_only_public_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default directory discovery sees only public destinations throughout publication."""
    benchmark = tmp_path / "benchmark.json"
    analysis = tmp_path / "analysis.json"
    sync = os.fsync
    public = {benchmark.name, analysis.name}

    def visible_entries() -> set[str]:
        """List entries using ordinary shell wildcard semantics."""
        return set(glob.glob("*", root_dir=tmp_path))

    def sync_and_observe(fd: int) -> None:
        """Check the directory while staged files, journals and the commit marker are live."""
        sync(fd)
        assert visible_entries() <= public

    with ExitStack() as stages:
        staged_benchmark = stage_report({"v": 1}, benchmark, stages)
        staged_analysis = stage_report({"v": 2}, analysis, stages)
        assert not visible_entries()
        monkeypatch.setattr(os, "fsync", sync_and_observe)
        publish_report_pair(staged_benchmark, benchmark, staged_analysis, analysis)
    assert visible_entries() == public


@pytest.mark.usefixtures("uncontended_publication")
def test_pair_commit_requires_no_additional_payload_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A metadata-only commit can complete when new marker files have a zero-byte allowance."""
    benchmark, analysis = tmp_path / "benchmark.json", tmp_path / "analysis.json"
    rename = Path.replace
    limits = resource.getrlimit(resource.RLIMIT_FSIZE)

    def limit_after_install(path: Path, destination: Path) -> Path:
        """Restrict new file sizes once the second payload reaches its destination."""
        installed = rename(path, destination)
        if destination == analysis:
            resource.setrlimit(resource.RLIMIT_FSIZE, (0, limits[1]))
        return installed

    with ExitStack() as stages:
        staged_benchmark = stage_report({"v": 1}, benchmark, stages)
        staged_analysis = stage_report({"v": 2}, analysis, stages)
        monkeypatch.setattr(Path, "replace", limit_after_install)
        previous_handler = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        try:
            publish_report_pair(staged_benchmark, benchmark, staged_analysis, analysis)
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, limits)
            signal.signal(signal.SIGXFSZ, previous_handler)
    assert json.loads(benchmark.read_bytes()) == {"v": 1}
    assert json.loads(analysis.read_bytes()) == {"v": 2}
