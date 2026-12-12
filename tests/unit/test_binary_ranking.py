"""Check positive-class identity and orientation without fitting on held-out data."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from sklearn.dummy import DummyClassifier

from eda_studio.application import build_analysis_report, run_benchmark
from eda_studio.data.schema import dataframe_signature
from eda_studio.modeling.benchmarking import benchmark_candidates
from eda_studio.modeling.metrics import scoring
from eda_studio.reporting.storage import benchmark_experiment_id


class ReversedProbability(DummyClassifier):
    """Expose known probabilities with the positive label in column zero."""

    classes_ = np.array(["right", "left"])

    def predict_proba(self, X: pd.DataFrame) -> NDArray[np.float64]:
        """Give the second-ranked row a negative label in the test oracle."""
        positive = np.array([0.9, 0.8, 0.6, 0.1])
        return np.column_stack((positive, 1 - positive))


class ReversedMargin(ReversedProbability):
    """Offer a decision score for the second class alongside conflicting probabilities."""

    def decision_function(self, X: pd.DataFrame) -> NDArray[np.float64]:
        """Positive margins point at the left label."""
        return np.array([-2.0, 1.0, -1.0, 2.0])


@pytest.mark.parametrize(
    ("estimator", "ap", "auc"),
    [(ReversedProbability(), 5 / 6, 3 / 4), (ReversedMargin(), 1.0, 1.0)],
)
def test_reversed_estimator_classes(estimator: DummyClassifier, ap: float, auc: float) -> None:
    """Two positives at ranks 1 and 3 give AP=(1+2/3)/2 and three correct pairs."""
    X = pd.DataFrame({"x": range(4)})
    y = pd.Series(["right", "left", "right", "left"])
    metrics = scoring("classification", y)
    for key, expected in (("average_precision", ap), ("roc_auc", auc)):
        scorer = metrics[key]
        assert callable(scorer)
        assert math.isclose(scorer(estimator, X, y), expected)


@pytest.mark.parametrize(
    ("negative", "positive"), [("left", "right"), (0, 1), (1, 7), (False, True)]
)
def test_binary_benchmark_provenance(negative: str | int, positive: str | int) -> None:
    """Check real pipelines, immutable target labels, imbalance and both score partitions."""
    frame = pd.DataFrame({"x": range(24), "y": [positive, negative, negative] * 8})
    original = frame.copy()
    result = benchmark_candidates(
        frame, ["x"], "y", "classification", cv_splits=2, tree_estimators=10
    )
    design = result.summary["experiment_design"]
    ranking = design["binary_ranking"]
    assert json.loads(json.dumps(ranking, allow_nan=False)) == {
        "positive_class": positive,
        "convention": "higher ordered class (technical default)",
        "response_priority": ["decision_function", "predict_proba"],
    }
    assert type(ranking["positive_class"]) is type(positive)
    assert benchmark_experiment_id(design) != benchmark_experiment_id(
        design | {"binary_ranking": {}}
    )
    pd.testing.assert_frame_equal(frame, original)
    scores = result.scores.set_index("Model")
    assert scores["Failed Folds"].sum() == 0
    for prefix in ("Mean ", "Mean Train "):
        assert scores.at["DummyClassifier", prefix + "Roc Auc"] == 0.5
        assert scores.at["DummyClassifier", prefix + "Average Precision"] == 1 / 3


def test_history_requires_matching_binary_convention(tmp_path: Path) -> None:
    """Reject stale or absent AP provenance even if an older artifact is self-consistent."""
    frame = pd.DataFrame({"x": range(16), "target": ["right", "left"] * 8})
    output = tmp_path / "benchmark.json"
    report = tmp_path / "report.json"
    run_benchmark(
        frame,
        "target",
        "classification",
        source_name="fixture",
        categorical=[],
        exclude=[],
        group_column=None,
        cv_splits=2,
        tree_estimators=10,
        output=output,
        report_output=report,
    )
    saved = json.loads(output.read_text())
    assert json.loads(report.read_text())["benchmark"] == saved
    experiment = saved["experiment"]
    assert experiment["design"]["binary_ranking"]["positive_class"] == "right"
    for invalid in ({"binary_ranking": {"positive_class": "left"}}, None):
        experiment["design"] = invalid
        saved["experiment_id"] = benchmark_experiment_id(experiment)
        output.write_text(json.dumps(saved, allow_nan=False))
        current = build_analysis_report(frame, "target", "classification", benchmark_path=output)
        assert current["benchmark"] is None


@pytest.mark.parametrize("metric", ["Mean Roc Auc", "Mean Average Precision"])
def test_legacy_single_ranking_metric_needs_provenance(tmp_path: Path, metric: str) -> None:
    """A history file with only one ranking metric also needs an event definition."""
    frame = pd.DataFrame({"x": range(12), "target": [1, 7] * 6})
    path = tmp_path / "legacy.json"
    historical = {
        "target": "target",
        "target_type": "classification",
        "data_signature": dataframe_signature(frame),
        "scores": [{"Model": "DummyClassifier", metric: 0.5}],
        "summary": {"primary_metric": metric},
    }
    path.write_text(json.dumps(historical))
    report = build_analysis_report(frame, "target", "classification", benchmark_path=path)
    assert report["benchmark"] is None
    assert not report["meta"]["benchmark_available"]
