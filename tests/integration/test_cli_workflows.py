"""Exercise installed CLI entry points, report persistence and benchmark refresh."""

from __future__ import annotations

import json
import runpy
import sys
import warnings
from collections.abc import Sequence
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from eda_studio import application as app
from eda_studio import cli
from eda_studio.application import (
    build_analysis_report,
    diagnose_and_recommend,
    print_report,
    run_benchmark,
)
from eda_studio.cli import benchmark_main, main
from eda_studio.config import DEMO_DATA, OUTPUT_DIR
from eda_studio.contracts import BenchmarkReport, DiagnosticEvidence, TargetType
from eda_studio.data.schema import dataframe_signature
from eda_studio.data.sources import read_dataset
from eda_studio.reporting.storage import benchmark_experiment_id, load_matching_benchmark


@pytest.fixture
def source(tmp_path: Path) -> Path:
    """Write a deterministic dataset with both classes in every entity group."""
    path = tmp_path / "input.csv"
    pd.DataFrame(
        {
            "x": range(24),
            "category": ["a", "b"] * 12,
            "group": [i // 4 for i in range(24)],
            "target": [0, 1] * 12,
        }
    ).to_csv(path, index=False)
    return path


def test_analysis_and_benchmark_cli(
    source: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Run diagnostics without fitting, then explicitly benchmark and refresh the report."""
    report = tmp_path / "report.json"
    benchmark = tmp_path / "benchmark.json"
    common = ["--input", str(source), "--target", "target", "--exclude", "group"]
    monkeypatch.setattr(sys, "argv", ["eda-studio", *common, "--output", str(report)])
    with warnings.catch_warnings():
        main()
    summary = capsys.readouterr().out.splitlines()
    assert summary[1:-1] == [
        "DATASET DIAGNOSTICS COMPLETE — NO MODEL TRAINING OR CV EXECUTED",
        f"Source: {source}",
        "Shape: 24 rows \u00d7 4 columns",
        "Target: target (classification)",
        "Features: 2",
        f"Report: {report}",
    ]
    before = json.loads(report.read_text(encoding="utf-8"))
    meta = before["meta"]
    assert datetime.fromisoformat(meta["generated_at"]).tzinfo == UTC
    assert meta["memory_bytes"] == int(
        read_dataset(source).memory_usage(index=True, deep=True).sum()
    )
    assert meta["diagnostics_only"] is True
    assert meta["benchmark_available"] is False
    assert before["meta"]["source_name"] == source.name
    assert before["meta"]["features"] == ["x", "category"]
    assert before["recommendation"]["benchmark_available"] is False
    assert not benchmark.exists()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eda-studio-benchmark",
            *common,
            "--group-column",
            "group",
            "--cv-splits",
            "2",
            "--tree-estimators",
            "10",
            "--output",
            str(benchmark),
            "--report-output",
            str(report),
        ],
    )
    with warnings.catch_warnings():
        benchmark_main()
    assert "Baseline CV complete" in capsys.readouterr().out
    after = json.loads(report.read_text(encoding="utf-8"))
    saved = json.loads(benchmark.read_text(encoding="utf-8"))
    assert after["meta"]["features"] == ["x", "category"]
    assert after["meta"]["source_name"] == source.name
    assert after["recommendation"]["benchmark_available"] is True
    assert after["meta"]["benchmark_match"] == "exact_experiment"
    assert saved["summary"]["cv"] == "GroupKFold"
    assert saved["summary"]["cv_splits"] == 2
    assert saved["scores"]
    assert all(row["Failed Folds"] == 0 for row in saved["scores"])
    assert after["benchmark"] == saved
    monkeypatch.setattr(sys, "argv", ["eda-studio", *common, "--output", str(report)])
    with warnings.catch_warnings():
        main()
    refreshed = json.loads(report.read_text(encoding="utf-8"))
    assert refreshed["meta"]["diagnostics_only"] is True
    assert refreshed["meta"]["benchmark_available"] is True
    assert refreshed["benchmark"] == saved
    assert refreshed["recommendation"]["benchmark_available"] is True
    identity = saved["experiment"]
    assert identity["features"] == ["x", "category"]
    assert identity["group_column"] == "group"
    assert identity["design"]["requested_cv_splits"] == 2
    assert identity["design"]["fold_sizes"] == [[12, 12], [12, 12]]
    assert identity["design"]["tree_estimators"] == 10
    assert identity["design"]["random_state"] == 42
    assert identity["design"]["software"]["python"] == "3.12.1"
    assert app.__file__ is not None
    metrics_path = Path(app.__file__).with_name("modeling") / "metrics.py"
    assert (
        identity["design"]["software"]["source_sha256"]["modeling/metrics.py"]
        == sha256(metrics_path.read_bytes()).hexdigest()
    )
    assert set(identity["design"]["pipelines"]) == {row["Model"] for row in saved["scores"]}
    cache_scope: tuple[Path, str, str, str, list[str], list[str]] = (
        benchmark,
        saved["data_signature"],
        "target",
        "classification",
        [],
        ["group"],
    )
    assert load_matching_benchmark(*cache_scope, expected_experiment_id="different") is None
    assert load_matching_benchmark(*cache_scope, typed_data_signature="different-data") is None
    assert load_matching_benchmark(*cache_scope) == saved
    invalid_payload = dict(saved)
    invalid_payload["experiment"] = {**identity, "group_column": "different"}
    benchmark.write_text(json.dumps(invalid_payload), encoding="utf-8")
    assert load_matching_benchmark(*cache_scope) is None
    invalid_payload["experiment"] = []
    benchmark.write_text(json.dumps(invalid_payload), encoding="utf-8")
    assert load_matching_benchmark(*cache_scope) is None
    invalid_payload["experiment"] = {
        k: v for k, v in identity.items() if k != "typed_data_signature"
    }
    benchmark.write_text(json.dumps(invalid_payload), encoding="utf-8")
    assert load_matching_benchmark(*cache_scope) is None
    legacy = {k: v for k, v in saved.items() if k not in {"experiment", "experiment_id"}}
    benchmark.write_text(json.dumps(legacy), encoding="utf-8")
    assert (
        load_matching_benchmark(*cache_scope, expected_experiment_id=saved["experiment_id"]) is None
    )


@pytest.mark.parametrize("explicit", [False, True])
def test_benchmark_cli_forwards_default_and_selected_experiment(
    source: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    explicit: bool,
) -> None:
    """Keep the installed benchmark command and its application request in agreement."""
    output = tmp_path / "baseline scores.json" if explicit else OUTPUT_DIR / "benchmark.json"
    report_output = tmp_path / "analysis report.json" if explicit else OUTPUT_DIR / "report.json"
    input_path = source if explicit else DEMO_DATA
    seen: list[tuple[str, TargetType, dict[str, object]]] = []
    scores = pd.DataFrame({"Model": ["Demo"], "Mean RMSE": [1.5]})

    def run(
        frame: pd.DataFrame, target: str, task: TargetType, **options: object
    ) -> tuple[BenchmarkReport, Path, Path]:
        """Capture one complete explicit experiment request without repeating estimator fits."""
        pd.testing.assert_frame_equal(frame, read_dataset(input_path))
        seen.append((target, task, options))
        return BenchmarkReport(scores, {}), output, report_output

    monkeypatch.setattr(app, "run_benchmark", run)
    flags = [
        "--input",
        str(source),
        "--source-name",
        "selected data.csv",
        "--target",
        "target",
        "--task",
        "regression",
        "--categorical",
        "category",
        "--exclude",
        "x",
        "--group-column",
        "group",
        "--cv-splits",
        "3",
        "--tree-estimators",
        "27",
        "--output",
        str(output),
        "--report-output",
        str(report_output),
    ]
    monkeypatch.setattr(sys, "argv", ["eda-studio-benchmark", *(flags if explicit else [])])
    with warnings.catch_warnings():
        benchmark_main()
    expected = {
        "source_name": "selected data.csv" if explicit else str(DEMO_DATA),
        "categorical": ["category"] if explicit else [],
        "exclude": ["x"] if explicit else [],
        "group_column": "group" if explicit else None,
        "cv_splits": 3 if explicit else 5,
        "tree_estimators": 27 if explicit else 200,
        "output": output,
        "report_output": report_output,
    }
    target, task = ("target", "regression") if explicit else ("churn", "classification")
    assert seen == [(target, task, expected)]
    console = capsys.readouterr()
    assert console.err == ""
    lines = console.out.splitlines()
    assert lines[0].startswith("Baseline CV complete.")
    assert lines[1:3] == scores.to_string(index=False).splitlines()
    assert lines[-2:] == [f"Saved: {output}", f"Refreshed dashboard report: {report_output}"]


def test_cli_rejects_invalid_invocations(source: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject a browser request without serving and a benchmark with no target."""
    monkeypatch.setattr(sys, "argv", ["eda-studio", "--open-browser"])
    with (
        warnings.catch_warnings(),
        pytest.raises(SystemExit, match=r"^--open-browser requires --serve\.$"),
    ):
        main()
    monkeypatch.setattr(
        sys, "argv", ["eda-studio-benchmark", "--input", str(source), "--target", "bad"]
    )
    with warnings.catch_warnings(), pytest.raises(SystemExit, match="Benchmark could not be run"):
        benchmark_main()


@pytest.mark.parametrize(
    ("frame", "target", "options", "message"),
    [
        (
            pd.DataFrame({"x": range(8), "target": [0, 1] * 4}),
            "target",
            {"categorical_features": ["x", "x"]},
            "^categorical_features contains duplicate column names",
        ),
        (pd.DataFrame(), "target", {}, "^The uploaded dataset has no rows"),
        (
            pd.DataFrame({"target": [0, 1]}),
            "target",
            {},
            "^The dataset must contain a target and at least one feature",
        ),
        (
            pd.DataFrame([[1, 2]], columns=pd.Index(["x", "x"])),
            "target",
            {},
            "^The dataset contains duplicate column names. Rename them before analysis",
        ),
        (pd.DataFrame({"x": range(8), "target": [0, 1] * 4}), "bad", {}, "not found"),
        (
            pd.DataFrame({"x": range(8), "target": [0, 1] * 4}),
            "target",
            {"excluded_features": ["x", "x"]},
            "^excluded_features contains duplicate column names",
        ),
        (
            pd.DataFrame({"x": range(8), "target": [0, 1] * 4}),
            "target",
            {"excluded_features": ["bad"]},
            "not found",
        ),
        (
            pd.DataFrame({"x": range(8), "target": [0, 1] * 4}),
            "target",
            {"excluded_features": ["target"]},
            "^The target column cannot also be excluded from the analysis",
        ),
        (
            pd.DataFrame({"x": range(8), "target": [0, 1] * 4}),
            "target",
            {"excluded_features": ["x"]},
            "^At least one predictor must remain after exclusions",
        ),
        (
            pd.DataFrame({"x": range(8), "target": [0, 1] * 4}),
            "target",
            {"categorical_features": ["bad"]},
            "Categorical overrides",
        ),
    ],
)
def test_report_rejects_invalid_selection(
    frame: pd.DataFrame, target: str, options: dict[str, Any], message: str
) -> None:
    """Fail before analysis for malformed datasets and invalid selections."""
    with pytest.raises(ValueError, match=message):
        build_analysis_report(frame, target, "classification", benchmark_path=None, **options)


def test_analysis_cli_marks_requested_category_override(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Honor an explicit nominal interpretation of a numerically stored predictor."""
    output = tmp_path / "analysis.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eda-studio",
            "--input",
            str(source),
            "--target",
            "target",
            "--categorical",
            "x",
            "--output",
            str(output),
        ],
    )
    with warnings.catch_warnings():
        main()
    report = json.loads(output.read_text(encoding="utf-8"))
    roles = {item["feature"]: item["role"] for item in report["overview"]["schema"]}
    assert roles["x"] == "Categorical feature (override)"
    assert roles["category"] == "Categorical feature"
    assert report["meta"]["benchmark_available"] is False


def test_benchmark_application_identifies_missing_target(tmp_path: Path) -> None:
    """Identify both the missing target and its source without writing reports."""
    output = tmp_path / "benchmark.json"
    report = tmp_path / "report.json"
    with pytest.raises(ValueError, match=r"^Target 'absent' does not exist in sample\.csv\.$"):
        run_benchmark(
            pd.DataFrame({"x": range(8), "target": [0, 1] * 4}),
            "absent",
            "classification",
            source_name="sample.csv",
            categorical=[],
            exclude=[],
            group_column=None,
            cv_splits=2,
            tree_estimators=10,
            output=output,
            report_output=report,
        )
    assert not output.exists()
    assert not report.exists()


@pytest.mark.parametrize(
    ("exclude", "group", "splits", "message"),
    [
        (["bad"], None, 2, "Excluded columns not found"),
        (["target"], None, 2, "^The target column cannot be excluded"),
        ([], "bad", 2, "Group column"),
        ([], None, 1, "Benchmark could not be run"),
    ],
)
def test_benchmark_application_rejects_invalid_selection(
    tmp_path: Path, exclude: list[str], group: str | None, splits: int, message: str
) -> None:
    """Do not write results when the benchmark configuration is invalid."""
    frame = pd.DataFrame({"x": range(8), "target": [0, 1] * 4})
    output = tmp_path / "benchmark.json"
    report = tmp_path / "report.json"
    with pytest.raises(ValueError, match=message):
        run_benchmark(
            frame,
            "target",
            "classification",
            source_name="test.csv",
            categorical=[],
            exclude=exclude,
            group_column=group,
            cv_splits=splits,
            tree_estimators=10,
            output=output,
            report_output=report,
        )
    assert not output.exists()
    assert not report.exists()


@pytest.mark.parametrize(
    ("group", "categorical", "exclude", "same_output", "message"),
    [
        ("target", [], [], False, "^The target column cannot also be the group column"),
        ("group", ["group"], [], False, "Categorical overrides"),
        (None, ["bad"], [], False, "Categorical overrides"),
        (None, ["x"], ["x"], False, "Categorical overrides"),
        (None, ["x", "x"], [], False, "duplicate column"),
        (None, [], ["x", "x"], False, "duplicate column"),
        (None, [], [], True, "^Benchmark and analysis report outputs must be different paths"),
    ],
)
def test_benchmark_configuration_is_checked_before_fitting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    group: str | None,
    categorical: list[str],
    exclude: list[str],
    same_output: bool,
    message: str,
) -> None:
    """Invalid selections and conflicting output paths cannot start a benchmark."""

    def fail_if_started(*args: object, **kwargs: object) -> None:
        """Fail the regression if application validation delegates to fitting."""
        pytest.fail("Benchmark execution was reached for an invalid request")

    monkeypatch.setattr(app, "benchmark_candidates", fail_if_started)
    frame = pd.DataFrame({"x": range(8), "group": [0, 0, 1, 1] * 2, "target": [0, 1] * 4})
    benchmark_path = tmp_path / "benchmark.json"
    with pytest.raises(ValueError, match=message):
        run_benchmark(
            frame,
            "target",
            "classification",
            source_name="test.csv",
            categorical=categorical,
            exclude=exclude,
            group_column=group,
            cv_splits=2,
            tree_estimators=10,
            output=benchmark_path,
            report_output=benchmark_path if same_output else tmp_path / "report.json",
        )
    assert not benchmark_path.exists()


def test_analysis_report_defaults_and_experiment_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preserve default report metadata, categorical overrides and benchmark identity."""
    monkeypatch.chdir(tmp_path)
    frame = pd.DataFrame(
        {"code": list(range(30)) * 2, "signal": list(range(60)), "target": [0, 1] * 30}
    )
    signature = dataframe_signature(frame)
    scope: dict[str, object] = {
        "data_signature": signature,
        "target": "target",
        "target_type": "classification",
        "categorical_features": ["code"],
        "excluded_features": [],
    }
    artifact = {
        **scope,
        "scores": [{"Model": "DummyClassifier", "Mean Balanced Accuracy": 0.5}],
        "summary": {"primary_metric": "Mean Balanced Accuracy"},
    }
    path = tmp_path / "reports" / "latest" / "benchmark.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(artifact), encoding="utf-8")

    report = build_analysis_report(
        frame, "target", "classification", categorical_features=["code"], redundancy_threshold=0.55
    )
    assert report["meta"]["source_name"] == "uploaded dataset"
    assert report["meta"]["data_signature"] == signature
    assert report["meta"]["benchmark_match"] == "compatible_history"
    summary = report["associations"]["summary"]
    assert summary["high_cardinality_threshold"] == 30
    assert summary["high_cardinality_features"] == ["code"]
    assert summary["redundancy_threshold"] == 0.55
    assert summary["n_numeric_features"] == summary["n_categorical_features"] == 1
    assert report["benchmark"] == artifact

    missing = build_analysis_report(
        frame,
        "target",
        "classification",
        categorical_features=["code"],
        expected_experiment_id="another-experiment",
    )
    assert missing["benchmark"] is None
    assert missing["meta"]["benchmark_match"] is None

    identity = {**scope, "schema": 1, "typed_data_signature": "wrong-typed-frame"}
    mismatched_artifact = {
        **artifact,
        "experiment": identity,
        "experiment_id": benchmark_experiment_id(identity),
    }
    path.write_text(json.dumps(mismatched_artifact), encoding="utf-8")
    mismatched = build_analysis_report(
        frame,
        "target",
        "classification",
        categorical_features=["code"],
        high_cardinality_threshold=31,
    )
    assert mismatched["benchmark"] is None
    assert mismatched["meta"]["benchmark_match"] is None
    assert mismatched["associations"]["summary"]["high_cardinality_features"] == []


def test_diagnostic_recommendation_uses_feature_roles_and_target_support() -> None:
    """Derive encoding and evaluation guidance from actual diagnostic evidence."""
    frame = pd.DataFrame(
        {"code": list(range(30)) * 2, "signal": list(range(60)), "target": [0] * 55 + [1] * 5}
    )
    mixed = diagnose_and_recommend(
        frame, ["code", "signal"], "target", "classification", categorical_features=["code"]
    )
    numeric = diagnose_and_recommend(frame, ["signal"], "target", "classification")
    assert mixed.summary["high_cardinality_features"] == ["code"]
    assert mixed.summary["class_count"] == 2
    assert mixed.recommendation.task_type == "classification"
    assert any(
        "CatBoost with native categorical" in model
        for model in mixed.recommendation.candidate_models
    )
    assert any("OneHotEncoder" in advice for advice in mixed.recommendation.encoding_guidance)
    assert any("PR-AUC" in advice for advice in mixed.recommendation.encoding_guidance)
    assert any("largest class is about 11.0" in reason for reason in mixed.recommendation.rationale)
    assert any("Scale numeric" in advice for advice in numeric.recommendation.encoding_guidance)


def test_diagnostic_preserves_estimator_and_pair_scan_controls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Forward deterministic estimator settings and bound the requested pair scan."""
    original = app.diagnose
    seen: list[tuple[int, int, int, int]] = []

    def capture(
        frame: pd.DataFrame,
        features: Sequence[str],
        target: str,
        task: TargetType,
        *,
        categorical_features: Sequence[str] | None = None,
        redundancy_threshold: float = 0.85,
        high_cardinality_threshold: int = 30,
        n_neighbors: int = 3,
        random_state: int = 42,
        max_pairwise_features: int = 100,
    ) -> DiagnosticEvidence:
        """Record the boundary settings while computing the real evidence."""
        seen.append((n_neighbors, random_state, max_pairwise_features, high_cardinality_threshold))
        return original(
            frame,
            features,
            target,
            task,
            categorical_features=categorical_features,
            redundancy_threshold=redundancy_threshold,
            high_cardinality_threshold=high_cardinality_threshold,
            n_neighbors=n_neighbors,
            random_state=random_state,
            max_pairwise_features=max_pairwise_features,
        )

    monkeypatch.setattr(app, "diagnose", capture)
    frame = pd.DataFrame(
        {"a": list(range(12)), "b": list(range(12)), "c": [1, 2] * 6, "target": [0, 1] * 6}
    )
    predictors = ["a", "b", "c"]
    default = diagnose_and_recommend(frame, predictors, "target", "classification")
    bounded = diagnose_and_recommend(
        frame,
        predictors,
        "target",
        "classification",
        n_neighbors=2,
        random_state=17,
        max_pairwise_features=2,
        high_cardinality_threshold=9,
    )
    assert seen == [(3, 42, 100, 30), (2, 17, 2, 9)]
    assert default.summary["n_pairs_evaluated"] == 3
    assert bounded.summary["n_pairs_evaluated"] == 1
    assert bounded.summary["pairwise_truncated"] is True


def test_print_report_with_and_without_pairs(capsys: pytest.CaptureFixture[str]) -> None:
    """Show explicit empty-pair messaging and real feature-pair results."""
    frame = pd.DataFrame({"x": range(8), "z": range(8), "target": [0, 1] * 4})
    print_report(diagnose_and_recommend(frame, ["x"], "target", "classification"))
    assert "No feature pairs to report." in capsys.readouterr().out.splitlines()
    report = diagnose_and_recommend(frame, ["x", "z"], "target", "classification")
    print_report(report)
    output = capsys.readouterr().out
    lines = output.splitlines()
    assert "DATASET DIAGNOSTICS — CLASSIFICATION" in lines
    assert "Rows used: 8 | Features: 2 (numeric=2, categorical=0)" in lines
    assert "High-cardinality categorical features: None" in lines
    assert "FEATURE\u2013TARGET REPORT (top by Mutual Information)" in lines
    assert report.feature_report.to_string(index=False) in output
    assert "FEATURE-PAIR ASSOCIATIONS" in lines
    assert report.pair_report.to_string(index=False) in output
    assert "RECOMMENDATION" in lines
    assert report.recommendation.primary_strategy in lines
    assert [
        line[4:] for line in lines if line.startswith("  - ")
    ] == report.recommendation.candidate_models
    assert f"Confidence: {report.recommendation.confidence}" in lines


@pytest.mark.parametrize(
    "payload",
    [
        b"{invalid",
        b"null",
        b"[]",
        b"\xff",
        b'{"scores":NaN}',
        b'{"scores":[{"fitness":1e999}]}',
    ],
)
def test_corrupt_cached_benchmark_is_not_reused(tmp_path: Path, payload: bytes) -> None:
    """Reject invalid JSON, nonfinite values and invalid top-level cache shapes."""
    path = tmp_path / "benchmark.json"
    path.write_bytes(payload)
    assert load_matching_benchmark(path, "signature", "target", "classification", [], []) is None


@pytest.mark.parametrize(
    "invalid",
    [
        {"categorical_features": None},
        {"excluded_features": [3, "group"]},
        {"summary": []},
        {"summary": {"primary_metric": ["wrong"]}},
        {"scores": [None]},
        {"scores": []},
    ],
)
def test_invalid_cached_benchmark_shape(tmp_path: Path, invalid: dict[str, object]) -> None:
    """Reject otherwise matching cached reports whose containers cannot be consumed."""
    path = tmp_path / "benchmark.json"
    valid = {
        "data_signature": "signature",
        "target": "target",
        "target_type": "classification",
        "scores": [{"Model": "classic", "Mean F1 Macro": 0.5}],
        "summary": {"primary_metric": "Mean F1 Macro"},
    }
    path.write_text(json.dumps(valid | invalid), encoding="utf-8")
    assert load_matching_benchmark(path, "signature", "target", "classification", [], []) is None
    path.write_text(json.dumps(valid), encoding="utf-8")
    assert load_matching_benchmark(path, "signature", "target", "classification", [], []) == valid


@pytest.mark.parametrize(
    ("key", "different"),
    [
        ("data_signature", "another dataset"),
        ("target", "another target"),
        ("target_type", "regression"),
        ("categorical_features", ["another predictor"]),
        ("excluded_features", ["another exclusion"]),
    ],
)
def test_cache_rejects_conflicting_identity_even_with_matching_digest(
    tmp_path: Path, key: str, different: object
) -> None:
    """An internally valid digest cannot override conflicting outer report metadata."""
    path = tmp_path / "benchmark.json"
    identity: dict[str, object] = {
        "data_signature": "sample",
        "target": "target",
        "target_type": "classification",
        "categorical_features": ["kind"],
        "excluded_features": ["group"],
    }
    experiment = identity | {"schema": 1, "typed_data_signature": "typed-sample"}
    report = identity | {
        "summary": {"primary_metric": "Mean F1 Macro"},
        "scores": [{"Model": "classic", "Mean F1 Macro": 0.5}],
        "experiment": experiment,
        "experiment_id": benchmark_experiment_id(experiment),
    }
    path.write_text(json.dumps(report), encoding="utf-8")
    assert load_matching_benchmark(path, "sample", "target", "classification", ["kind"], ["group"])

    inconsistent = experiment | {key: different}
    report.update(experiment=inconsistent, experiment_id=benchmark_experiment_id(inconsistent))
    path.write_text(json.dumps(report), encoding="utf-8")
    assert (
        load_matching_benchmark(path, "sample", "target", "classification", ["kind"], ["group"])
        is None
    )


@pytest.mark.parametrize("metadata", [{"experiment": {}}, {"experiment_id": "incomplete"}])
def test_cache_rejects_half_of_a_versioned_identity(
    tmp_path: Path, metadata: dict[str, object]
) -> None:
    """A partially written identity cannot be read as an older compatible benchmark."""
    path = tmp_path / "benchmark.json"
    report = {
        "data_signature": "sample",
        "target": "target",
        "target_type": "classification",
        "summary": {"primary_metric": "Mean F1 Macro"},
        "scores": [{"Model": "classic", "Mean F1 Macro": 0.5}],
    }
    path.write_text(json.dumps(report | metadata), encoding="utf-8")
    assert load_matching_benchmark(path, "sample", "target", "classification", None, None) is None


@pytest.mark.parametrize("benchmark", [False, True])
def test_python_module_selects_the_requested_workflow(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, benchmark: bool
) -> None:
    """Exercise the same module dispatch used by the isolated HTTP benchmark worker."""
    assert cli.__file__ is not None
    output = tmp_path / "result.json"
    report = tmp_path / "report.json"
    args = ["--input", str(source), "--target", "target", "--output", str(output)]
    if benchmark:
        args = [
            "benchmark",
            *args,
            "--report-output",
            str(report),
            "--cv-splits",
            "2",
            "--tree-estimators",
            "10",
            "--exclude",
            "group",
        ]
    monkeypatch.setattr(sys, "argv", [cli.__file__, *args])
    with warnings.catch_warnings():
        runpy.run_path(cli.__file__, run_name="__main__")
    result = json.loads(output.read_text(encoding="utf-8"))
    if benchmark:
        assert result["summary"]["cv_splits"] == 2
        assert json.loads(report.read_text(encoding="utf-8"))["benchmark"] == result
    else:
        assert result["meta"]["target"] == "target"
        assert result["recommendation"]["benchmark_available"] is False
        assert not report.exists()


@pytest.mark.parametrize("previous", [False, True])
@pytest.mark.parametrize("failure", ["build", "serialize"])
def test_failed_report_build_preserves_benchmark_outputs(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, previous: bool, failure: str
) -> None:
    """A failed analysis refresh must leave both public artifact paths intact."""
    benchmark = tmp_path / "benchmark.json"
    report = tmp_path / "report.json"
    before = b'{"previous":true}'
    if previous:
        benchmark.write_bytes(before)
        report.write_bytes(before)

    def fit(*_args: object, **_kwargs: object) -> BenchmarkReport:
        """Supply successful fold evidence before the report builder fails."""
        scores = pd.DataFrame({"Model": ["DummyClassifier"], "Mean Balanced Accuracy": [0.5]})
        return BenchmarkReport(
            scores, {"experiment_design": {}, "primary_metric": "Mean Balanced Accuracy"}
        )

    def fail_report(*_args: object, **_kwargs: object) -> dict[str, Any]:
        """Simulate a report calculation or JSON encoding failure after fitting."""
        if failure == "build":
            raise ValueError("analysis could not be completed")
        return {"unsupported": float("nan")}

    monkeypatch.setattr(app, "benchmark_candidates", fit)
    monkeypatch.setattr(app, "build_analysis_report", fail_report)
    with pytest.raises(ValueError, match="analysis could not be completed|Out of range float"):
        run_benchmark(
            read_dataset(source),
            "target",
            "classification",
            source_name=source.name,
            categorical=[],
            exclude=[],
            group_column=None,
            cv_splits=2,
            tree_estimators=10,
            output=benchmark,
            report_output=report,
        )
    if previous:
        assert benchmark.read_bytes() == report.read_bytes() == before
    else:
        assert not benchmark.exists() and not report.exists()
    assert not list(tmp_path.glob(".eda-report-*"))


def test_group_column_is_automatically_excluded(source: Path, tmp_path: Path) -> None:
    """Preserve a numeric category override and exclude the grouping key in both artifacts."""
    frame = pd.read_csv(source)
    frame["zone"] = [1, 2, 3] * 8
    result, output, report_path = run_benchmark(
        frame,
        "target",
        "classification",
        source_name=source.name,
        categorical=["zone"],
        exclude=[],
        group_column="group",
        cv_splits=2,
        tree_estimators=10,
        output=tmp_path / "benchmark.json",
        report_output=tmp_path / "report.json",
    )
    assert result.summary["n_features"] == 3
    assert result.summary["n_categorical_features"] == 2
    assert result.summary["n_numeric_features"] == 1
    assert result.summary["cv"] == "GroupKFold"
    saved = json.loads(output.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["excluded_features"] == ["group"]
    assert saved["categorical_features"] == saved["experiment"]["categorical_features"] == ["zone"]
    assert "group" not in report["meta"]["features"]
    assert report["benchmark"] == saved
    assert report["meta"]["benchmark_match"] == "exact_experiment"
    roles = {r["feature"]: r["role"] for r in report["overview"]["schema"]}
    assert roles["zone"] == "Categorical feature (override)"


def test_cli_serve_dispatch(source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pass the generated report and local binding options to the server lifecycle."""
    from eda_studio import server as dashboard

    report = tmp_path / "report.json"
    calls: list[tuple[str, int, Path, Path, bool]] = []

    def serve(
        host: str, port: int, *, report_path: Path, benchmark_path: Path, open_browser: bool
    ) -> None:
        """Capture the server boundary without blocking on its event loop."""
        assert report_path.is_file()
        calls.append((host, port, report_path, benchmark_path, open_browser))

    monkeypatch.setattr(dashboard, "serve_dashboard", serve)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eda-studio",
            "--input",
            str(source),
            "--target",
            "target",
            "--output",
            str(report),
            "--host",
            "localhost",
            "--port",
            "8766",
            "--serve",
            "--open-browser",
        ],
    )
    with warnings.catch_warnings():
        main()
    assert calls == [("localhost", 8766, report, tmp_path / "benchmark.json", True)]


def test_analysis_defaults_and_feature_lists() -> None:
    """Keep the demo safe by default and preserve multi-column overrides in order."""
    parser = cli.build_parser()
    assert vars(parser.parse_args([])) == {
        "input": str(DEMO_DATA),
        "target": "churn",
        "task": "classification",
        "categorical": [],
        "exclude": [],
        "output": str(OUTPUT_DIR / "report.json"),
        "host": "127.0.0.1",
        "port": 8765,
        "serve": False,
        "open_browser": False,
    }
    selected = parser.parse_args(
        [
            "--task",
            "regression",
            "--categorical",
            "zone",
            "code",
            "--exclude",
            "id",
            "time",
        ]
    )
    assert selected.task == "regression"
    assert selected.categorical == ["zone", "code"]
    assert selected.exclude == ["id", "time"]
    assert parser.parse_args(["--categorical", "--exclude"]).exclude == []


@pytest.mark.parametrize("benchmark", [False, True])
def test_command_guidance_and_task_validation(
    benchmark: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Explain predictor exclusions and reject unsupported tasks before reading data."""
    command = benchmark_main if benchmark else main
    name = "eda-studio-benchmark" if benchmark else "eda-studio"
    monkeypatch.setattr(sys, "argv", [name, "--help"])
    monkeypatch.setenv("COLUMNS", "120")
    with warnings.catch_warnings(), pytest.raises(SystemExit) as help_exit:
        command()
    assert help_exit.value.code == 0
    help_text = " " + " ".join(capsys.readouterr().out.split()) + " "
    guidance = (
        [
            "Run explicit leakage-aware baseline cross-validation.",
            "Display name to store in the report when input is a temporary upload.",
            "Columns kept in EDA but excluded from benchmark predictors.",
            "Optional entity/group column. It is excluded from predictors and used with GroupKFold.",
        ]
        if benchmark
        else [
            "Run Python-based dataset diagnostics and launch the HTML results dashboard.",
            "CSV path (default: synthetic demo dataset).",
            "Target column (default: churn).",
            "Force numeric-coded columns to categorical.",
            "Keep columns in EDA but exclude them from feature metrics and recommendations.",
            "Start the local HTML dashboard after generating the report.",
            "Open the dashboard in the default browser (requires --serve).",
        ]
    )
    for message in guidance:
        assert f" {message} " in help_text
    assert "{classification,regression}" in help_text
    monkeypatch.setattr(sys, "argv", [name, "--task", "clustering"])
    with warnings.catch_warnings(), pytest.raises(SystemExit) as invalid:
        command()
    assert invalid.value.code == 2
    assert "invalid choice" in capsys.readouterr().err
