"""Exercise analytical support, category identity and reproducible benchmark evidence."""

from __future__ import annotations

import hashlib
import json
import math
import signal
import struct
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from types import FrameType
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pandas.util import hash_pandas_object

from eda_studio.application import build_analysis_report
from eda_studio.data import schema
from eda_studio.data.schema import dataframe_signature, typed_dataframe_signature
from eda_studio.diagnostics.associations import mutual_information_scores
from eda_studio.diagnostics.distributions import distribution_for_column, scale_extreme_series
from eda_studio.diagnostics.strategies import diagnose
from eda_studio.modeling.benchmarking import benchmark_candidates


def test_history_respects_semantic_override(tmp_path: Path) -> None:
    """Reject numeric history when the same bytes now describe a nominal predictor."""
    frame = pd.DataFrame({"x": [1, 2] * 5, "target": ["cold", "hot"] * 5})
    history = tmp_path / "prior.json"
    history.write_text(
        json.dumps(
            {
                "data_signature": dataframe_signature(frame),
                "target": "target",
                "target_type": "classification",
                "scores": [{"Model": "DummyClassifier", "Mean Balanced Accuracy": 0.5}],
                "summary": {"primary_metric": "Mean Balanced Accuracy"},
            }
        )
    )
    report = build_analysis_report(
        frame, "target", "classification", categorical_features=["x"], benchmark_path=history
    )
    assert report["benchmark"] is None
    row = report["associations"]["feature_target"][0]
    assert row["Theil's U (target | feature)"] == 1.0
    assert row["Bias-corrected Cramer's V"] == 1.0
    numeric = diagnose(frame, ["x"], "target", "classification")
    assert numeric.feature_report.iloc[0]["Eta"] == 1.0


def test_support_survives_preceding_complete_profile() -> None:
    """Exclude infinities on either side and keep later singleton profile findings."""
    frame = pd.DataFrame(
        {
            "full": range(6),
            "left": [1.0, 2.0, -np.inf, np.nan, np.nan, np.nan],
            "right": [1.0, 2.0, 3.0, -np.inf, np.nan, np.nan],
            "single": [1.0] + [np.nan] * 5,
            "target": range(6),
        }
    )
    findings = diagnose(frame, ["full", "left", "right", "single"], "target", "regression").summary[
        "findings"
    ]
    report = build_analysis_report(
        frame[["single", "target"]], "target", "regression", benchmark_path=None
    )
    schema = {r["feature"]: r for r in report["overview"]["schema"]}
    assert schema["single"]["unique_pct"] == 100
    assert any(
        f["scope"] == "single" and f.get("metric") == "Std" and f["support"] == 1 for f in findings
    )
    for pair in (("left", "right"), ("full", "right")):
        support = [
            f["support"]
            for f in findings
            if f["scope"] == pair and f.get("metric") == "Pearson |r|"
        ]
        if pair[0] == "left":
            assert support == [2]
        else:
            assert not support
    assert any(
        f["scope"] == ("full", "left") and f.get("metric") == "Pearson |r|" and f["support"] == 2
        for f in findings
    )


@pytest.mark.parametrize("dtype", ["Float64", "object"])
def test_extreme_scaling_keeps_alignment_and_finite_support(dtype: str) -> None:
    """Preserve nonconsecutive row labels and missing values across the scaling boundary."""
    for exponent in (-451, -450, 450, 451):
        value = math.ldexp(0.75, exponent)
        series = pd.Series([value, pd.NA, -value], index=[9, 4, 7], dtype=dtype)
        scaled, power = scale_extreme_series(series)
        assert power == (exponent if abs(exponent) > 450 else 0)
        assert scaled.index.equals(series.index) and pd.isna(scaled.loc[4])
        assert math.ldexp(float(scaled.loc[9]), power) == value
        assert math.ldexp(float(scaled.loc[7]), power) == -value


def test_extreme_scaling_reads_immutable_float_buffers() -> None:
    """Scale finite values and retain missing support when the source buffer is immutable."""
    value = math.ldexp(0.75, 500)
    raw = np.array([value, np.nan, -value], dtype=np.float64).tobytes()
    values = pd.Series(np.frombuffer(raw, dtype=np.float64), copy=False)
    scaled, exponent = scale_extreme_series(values)
    assert exponent == 500
    assert scaled.iloc[0] == 0.75 and scaled.iloc[2] == -0.75
    assert pd.isna(scaled.iloc[1])


def test_category_labels_and_exact_plot_budget() -> None:
    """Keep equal numeric values together and avoid an empty overflow bucket."""
    series = pd.Series([1, "1", Decimal("1.0"), Fraction(1, 1)], dtype=object)
    # Equal numeric scalars form one group, text forms a second.
    result = distribution_for_column(
        series, is_target=False, task_type="classification", top_categories=2
    )
    assert result["plot_categories"] == result["categories"]
    assert sorted(r["count"] for r in result["categories"]) == [1, 3]


def test_missing_category_cannot_alias_real_sentinel() -> None:
    """A label collision must preserve all discrete information, including the missing group."""
    sentinel = "__MODEL_SELECTION_MISSING__"
    values = [sentinel, "_", None] * 8
    frame = pd.DataFrame({"x": values})
    target = pd.Series([0, 1, 2] * 8)

    def expired(signum: int, context: FrameType | None) -> None:
        """Fail the test call if allocating a missing label fails to progress."""
        raise AssertionError("Cannot resolve a real-label and missing-category collision")

    # Mutmut runs this call on the main thread under POSIX. Bound the analytical
    # assertion so an endless collision produces a call failure before a worker timeout.
    if sys.platform != "win32":
        previous = signal.signal(signal.SIGALRM, expired)
        timer = signal.setitimer(signal.ITIMER_REAL, 0.5)
    try:
        scores = mutual_information_scores(frame, target, [], ["x"], "classification", 3, 42)
    finally:
        if sys.platform != "win32":
            signal.setitimer(signal.ITIMER_REAL, *timer)
            signal.signal(signal.SIGALRM, previous)
    assert math.isclose(scores["x"], math.log(3))


def test_object_identity_includes_defining_module() -> None:
    """Same-named nominal scalar classes in different modules must remain distinguishable."""
    first = type("Label", (str,), {"__module__": "first"})
    second = type("Label", (str,), {"__module__": "second"})
    a = pd.DataFrame({"x": [first("v")]})
    b = pd.DataFrame({"x": [second("v")]})
    assert typed_dataframe_signature(a, "shared") != typed_dataframe_signature(b, "shared")


def test_seeded_folds_and_serialized_pipeline() -> None:
    """Check ordered seed-13 partitions and typed constructor evidence on a real mixed fit."""
    frame = pd.DataFrame(
        {
            "x": [1.0, 2.0, -np.inf, 4.0, 5.0, 6.0, 7.0, 8.0],
            "c": ["a", "b", None, "d"] * 2,
            "y": [0, 1] * 4,
        }
    )
    # The ambient stream must give different folds if the requested seed is dropped.
    ambient = np.random.get_state()
    try:
        np.random.seed(0)
        result = benchmark_candidates(
            frame,
            ["x", "c"],
            "y",
            "classification",
            cv_splits=2,
            random_state=13,
            tree_estimators=10,
        )
    finally:
        np.random.set_state(ambient)
    design = result.summary["experiment_design"]
    train = (2, 3, 5, 6)
    test = (0, 1, 4, 7)
    stream = b"".join(struct.pack("<5q", 4, *part) for part in (train, test, test, train))
    assert design["folds_sha256"] == hashlib.sha256(stream).hexdigest()
    pipeline = design["pipelines"]["DummyClassifier"]
    assert pipeline["class"] == "sklearn.pipeline.Pipeline"
    params = pipeline["parameters"]
    assert "model" not in params
    transforms = params["steps"][0][1]["parameters"]["transformers"]
    categorical = transforms[1][1]["parameters"]["steps"]
    assert categorical[0][1]["parameters"]["missing_values"] == {"float": "nan"}
    assert categorical[1][1]["parameters"]["dtype"] == {"type": "numpy.float64"}


def test_nominal_association_does_not_require_sortable_categories() -> None:
    """Association and information metrics must accept incomparable nominal labels."""
    from datetime import date

    from eda_studio.diagnostics.associations import (
        correlation_ratio,
        cramers_v_bias_corrected,
        theils_u,
    )

    x = pd.Series([date(2020, 1, 1), 1] * 12, dtype=object)
    y = pd.Series([date(2021, 1, 1), 2] * 12, dtype=object)
    values = pd.Series([0, 1] * 12)
    assert cramers_v_bias_corrected(x, y) == 1
    assert theils_u(x, y) == 1
    assert correlation_ratio(x, values) == 1
    assert math.isclose(
        mutual_information_scores(pd.DataFrame({"x": x}), y, [], ["x"], "classification", 3, 42)[
            "x"
        ],
        math.log(2),
    )


def test_perfect_associations_remain_inside_the_unit_interval() -> None:
    """Roundoff on perfectly associated, unbalanced tables cannot exceed one."""
    from eda_studio.diagnostics.associations import cramers_v_bias_corrected, theils_u

    for count, other in [(88, 77), (12, 13)]:
        labels = pd.Series(["first"] * count + ["other"] * other)
        assert 0.999999999999 <= cramers_v_bias_corrected(labels, labels) <= 1
        assert 0.999999999999 <= theils_u(labels, labels) <= 1


def test_numeric_associations_preserve_rank_and_direction() -> None:
    """Compare signed monotone feature-target and absolute feature-pair evidence."""
    frame = pd.DataFrame(
        {"curved": [-1, -2, -4, -8, -16, -32], "linear": range(6), "target": range(6)}
    )
    result = diagnose(frame, ["curved", "linear"], "target", "regression")
    row = result.feature_report.set_index("Feature").loc["curved"]
    pearson: object = row["Pearson r"]
    assert isinstance(pearson, float) and -1 < pearson < 0
    spearman: object = row["Spearman rho"]
    assert isinstance(spearman, float) and math.isclose(spearman, -1)
    pair = result.pair_report.iloc[0]
    assert str(pair["Metric"]) == "Spearman |rho|"
    association: object = pair["Association"]
    assert isinstance(association, float | int) and math.isclose(association, 1)


def test_category_display_collisions_keep_distinct_labels_and_counts() -> None:
    """Display indistinguishable nominal values under distinct report labels."""
    from enum import Enum

    class Alias(Enum):
        """Distinct category identities that share one display label."""

        FIRST = 1
        SECOND = 2

        def __str__(self) -> str:
            """Return the common display label."""
            return "label"

    series = pd.Series(["label", Alias.FIRST, Alias.SECOND, None, 5], dtype=object)
    result = distribution_for_column(series, is_target=False, task_type="classification")
    counts = {row["category"]: row["count"] for row in result["categories"]}
    assert counts == {"label": 1, "label (2)": 1, "label (3)": 1, "(Missing)": 1, "5": 1}


def test_singleton_numeric_profile_after_singleton_nominal() -> None:
    """Keep recording unavailable statistics after a nominal feature with no finding."""
    frame = pd.DataFrame(
        {
            "nominal": ["single", None, None, None, None, None],
            "numeric": [1.0, np.nan, np.nan, np.nan, np.nan, np.nan],
            "target": range(6),
        }
    )
    report = diagnose(frame, ["nominal", "numeric"], "target", "regression")
    assert report.column_report["Feature"].tolist() == ["nominal", "numeric"]
    assert any(
        row["scope"] == "numeric" and row.get("metric") == "Std" and row["support"] == 1
        for row in report.summary["findings"]
    )


def test_diagnostics_default_pair_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """Disclose the default feature cap without computing thousands of pair metrics."""
    from eda_studio.diagnostics import strategies

    def empty_pairs(*args: object) -> pd.DataFrame:
        """Isolate pair calculation after the scope has been selected."""
        return pd.DataFrame()

    monkeypatch.setattr(strategies, "_pair_associations", empty_pairs)
    features = [f"c{i}" for i in range(101)]
    frame = pd.DataFrame({name: ["constant"] * 6 for name in features} | {"target": list(range(6))})
    report = diagnose(frame, features, "target", "regression")
    assert report.summary["pairwise_truncated"]
    assert report.summary["pairwise_features_evaluated"] == features[:100]


def test_default_benchmark_preserves_module_identity_and_tree_budget() -> None:
    """Distinguish same-looking scalar classes across modules using real held-out folds."""
    left = type("Category", (str,), {"__module__": "first_domain"})
    right = type("Category", (str,), {"__module__": "other_domain"})
    frame = pd.DataFrame(
        {
            "category": pd.Series([left("value"), right("value")] * 8, dtype=object),
            "target": [0, 1] * 8,
        }
    )
    result = benchmark_candidates(frame, ["category"], "target", "classification", cv_splits=2)
    assert result.summary["experiment_design"]["tree_estimators"] == 200
    scores = result.scores.set_index("Model")["Mean Balanced Accuracy"]
    assert scores.at["LogisticRegression"] == 1


def test_missing_bucket_preserves_information_rank_ties() -> None:
    """Keep the same rank for identical nominal partitions with an explicit or missing label."""
    labels = [0, 2, 0, 2, 0, 3, 3, 1, 1, 2, 0, 2]
    frame = pd.DataFrame(
        {
            "observed": [str(v) for v in labels],
            "has_missing": [str(v) if v != 3 else None for v in labels],
            "target": [1, 0, 0, 1, 1, 2, 1, 2, 2, 1, 2, 0],
        }
    )
    result = diagnose(frame, ["observed", "has_missing"], "target", "classification")
    assert sorted(result.feature_report["MI Rank"].tolist()) == [1.0, 1.0]


def test_unavailable_pair_magnitudes_keep_numeric_schema() -> None:
    """Expose uncomputed metrics as numeric missing values in the public pair table."""
    frame = pd.DataFrame({"a": ["x", "y"] * 4, "b": ["m", "m", "n", "n"] * 2, "target": [0, 1] * 4})
    result = diagnose(frame, ["a", "b"], "target", "classification")
    missing = result.pair_report[["Pearson |r|", "Spearman |rho|", "Eta"]]
    assert missing.select_dtypes(include="number").columns.tolist() == missing.columns.tolist()
    assert missing.isna().to_numpy().all()


def test_unused_declared_class_does_not_divide_by_zero() -> None:
    """Represent the imbalance ratio as unavailable when a declared class has zero support."""
    classes = pd.Categorical(["a", "b"] * 5, categories=["a", "b", "unseen"])
    frame = pd.DataFrame({"x": range(10), "target": classes})
    result = diagnose(frame, ["x"], "target", "classification")
    assert result.summary["n_rows_used"] == 10
    assert result.summary["class_imbalance_ratio"] is None


@pytest.mark.parametrize("byte_order", ["<u8", ">u8"])
def test_typed_signature_preserves_hash_byte_order(
    monkeypatch: pytest.MonkeyPatch, byte_order: str
) -> None:
    """Require the same persisted identity for either byte order of pandas hash values."""
    frame = pd.DataFrame({"label": pd.Series([1, "1", None], dtype=object)})

    def ordered_hashes(values: pd.Series[Any], *, index: bool) -> pd.Series[Any]:
        """Emulate host byte order while preserving every real pandas hash value."""
        return hash_pandas_object(values, index=index).astype(np.dtype(byte_order))

    monkeypatch.setattr(schema, "hash_pandas_object", ordered_hashes)
    assert typed_dataframe_signature(frame, "shared") == (
        "6880a19f8c081a34da2a65884ee9b9bc708e8d2cc06678f886fcbdcb1f559f2d"
    )
