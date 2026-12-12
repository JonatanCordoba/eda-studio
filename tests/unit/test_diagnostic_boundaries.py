"""Verify degenerate association inputs and diagnostic evidence boundaries."""

from __future__ import annotations

import json
from math import isclose, log, sqrt
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from eda_studio.application import build_analysis_report, diagnose_and_recommend
from eda_studio.contracts import DiagnosticReport, TargetType
from eda_studio.data.schema import column_series
from eda_studio.diagnostics.associations import cramers_v_bias_corrected, mutual_information_scores
from eda_studio.diagnostics.distributions import distribution_for_column
from eda_studio.diagnostics.profiling import column_profile, overview
from eda_studio.diagnostics.strategies import diagnose
from eda_studio.modeling.recommendations import build_model_recommendation, recommend


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"redundancy_threshold": 1.1}, "redundancy_threshold must be between 0 and 1."),
        ({"high_cardinality_threshold": 1}, "high_cardinality_threshold must be >= 2."),
        ({"max_pairwise_features": 1}, "max_pairwise_features must be >= 2."),
        ({"n_neighbors": 0}, "n_neighbors must be >= 1."),
    ],
)
def test_invalid_diagnostic_options(options: dict[str, Any], message: str) -> None:
    """Reject impossible diagnostic configurations before computing associations."""
    frame = pd.DataFrame({"x": range(8), "target": [0, 1] * 4})
    with pytest.raises(ValueError) as error:
        diagnose(frame, ["x"], "target", "classification", **options)
    assert str(error.value) == message


def test_undefined_associations_and_empty_distribution() -> None:
    """Do not report numeric association or histogram evidence without support."""
    assert np.isnan(cramers_v_bias_corrected(pd.Series(["a"]), pd.Series(["b"])))
    assert np.isnan(cramers_v_bias_corrected(pd.Series(["a", "b"]), pd.Series(["x", "y"])))
    tiny = pd.DataFrame({"x": [1, 2, 3]})
    scores = mutual_information_scores(
        tiny, pd.Series([0, 1, 0]), ["x"], [], "classification", 3, 42
    )
    assert np.isnan(scores["x"])
    distribution = distribution_for_column(
        pd.Series([np.nan, np.nan]), is_target=False, task_type="regression"
    )
    assert distribution == {
        "kind": "numeric",
        "count": 0,
        "missing": 2,
        "positive_infinity": 0,
        "negative_infinity": 0,
        "bins": [],
        "box": None,
        "undefined": {"box": "no_finite_observations"},
    }


def test_mi_preserves_real_missing_label_and_constant_features() -> None:
    """Distinguish an actual sentinel-like category from missing data."""
    frame = pd.DataFrame(
        {
            "category": ["__MODEL_SELECTION_MISSING__", None, "other"] * 8,
            "constant": [1.0] * 24,
            "nominal_constant": ["one"] * 24,
        }
    )
    target = pd.Series([0, 1, 1] * 8)
    result = mutual_information_scores(
        frame, target, ["constant"], ["category", "nominal_constant"], "classification", 3, 42
    )
    assert result["category"] > 0.5
    assert np.isnan(result["constant"])
    assert np.isnan(result["nominal_constant"])


def test_pair_limit_and_original_dataset_quality() -> None:
    """Expose bounded pair scans, missingness and identifiers in report evidence."""
    frame = pd.DataFrame(
        {
            "x": list(range(24)),
            "missing": [np.nan] * 24,
            "constant": [1.0] * 24,
            "id": [f"id-{i}" for i in range(24)],
            "target": [0] * 22 + [1, 1],
        }
    )
    report = build_analysis_report(frame, "target", "classification", benchmark_path=None)
    quality = report["overview"]["quality"]
    assert "constant" in quality["constant_columns"]
    assert "missing" in quality["all_missing_columns"]
    assert "id" in quality["identifier_candidates"]
    evidence = diagnose_and_recommend(
        frame, ["x", "missing", "constant"], "target", "classification", max_pairwise_features=2
    )
    assert evidence.summary["pairwise_truncated"] is True
    assert evidence.summary["n_pairs_evaluated"] == 1
    assert "x" in evidence.summary["pairwise_features_evaluated"]
    assert any(f["code"] == "pairwise_truncated" for f in evidence.summary["findings"])
    assert any("imbalance" in note.lower() for note in evidence.summary["notes"])
    assert any("entirely missing" in note for note in evidence.summary["notes"])
    recommendation = build_model_recommendation(evidence, {"scores": [], "summary": {}})
    assert recommendation["existing_cv_leader"] is None
    assert recommendation["benchmark_available"] is True
    assert any("not exhaustive" in note for note in recommendation["rationale"])
    assert "missing" in recommendation["high_missing_features"]


@pytest.mark.parametrize("scale", [1e-300, 1e300])
@pytest.mark.parametrize("use_as_predictor", [False, True])
def test_analysis_report_preserves_dispersion_for_extreme_finite_scales(
    scale: float, use_as_predictor: bool
) -> None:
    """Keep original numeric units across overview, profile and feature selection."""
    frame = pd.DataFrame(
        {
            "extreme": [-scale, 0.0, 0.0, scale] * 3,
            "signal": [1, 2, 3, 4] * 3,
            "target": [0, 1, 0, 1] * 3,
        }
    )
    original = frame.copy(deep=True)
    report = build_analysis_report(
        frame,
        "target",
        "classification",
        excluded_features=[] if use_as_predictor else ["extreme"],
        benchmark_path=None,
    )
    expected_std = sqrt(6 / 11)
    overview = report["overview"]
    summary = next(row for row in overview["describe"] if row["Feature"] == "extreme")
    assert isclose(summary["std"] / scale, expected_std, rel_tol=1e-9)
    assert summary["mean"] == 0.0 and summary["max"] == scale
    assert overview["head"][0]["extreme"] == -scale
    if use_as_predictor:
        profile = next(row for row in overview["feature_quality"] if row["Feature"] == "extreme")
        assert isclose(profile["Std"] / scale, expected_std, rel_tol=1e-9)
        assert profile["Mean"] == 0.0 and profile["Min"] == -scale
        associations = report["associations"]["feature_target"]
        estimate = next(row for row in associations if row["Feature"] == "extreme")
        assert estimate["Mutual Information (nats)"] >= 0
    pd.testing.assert_frame_equal(frame, original)


def test_analysis_report_keeps_finite_floats_in_source_rows_and_statistics() -> None:
    """Keep small genuine measurements distinct from zero throughout JSON export."""
    tiny = 1.234567891234567e-12
    precise = 1.234567891234567
    frame = pd.DataFrame(
        {
            "tiny": [tiny, -tiny, 0.0, np.nan] * 2,
            "precise": [precise, np.nan, 2.0, 3.0] * 2,
            "day": pd.to_datetime(pd.Series(["2026-01-01", None, "2026-01-03", "2026-01-04"] * 2)),
            "target": [0, 0, 1, 1] * 2,
        }
    )
    report = build_analysis_report(
        frame, "target", "classification", excluded_features=["day"], benchmark_path=None
    )
    encoded = json.dumps(report, allow_nan=False)
    overview = json.loads(encoded)["overview"]
    assert overview["head"][0] == {
        "tiny": tiny,
        "precise": precise,
        "day": "2026-01-01T00:00:00.000",
        "target": 0,
    }
    assert overview["head"][1]["precise"] is None and overview["head"][1]["day"] is None
    assert overview["head"][2]["tiny"] == 0.0
    assert overview["head"][3]["tiny"] is None
    profile = next(row for row in overview["feature_quality"] if row["Feature"] == "tiny")
    describe = next(row for row in overview["describe"] if row["Feature"] == "tiny")
    assert isclose(profile["Std"] / tiny, sqrt(4 / 5), rel_tol=1e-12)
    assert isclose(describe["std"] / tiny, sqrt(4 / 5), rel_tol=1e-12)


def test_analysis_overview_describes_original_data_and_roles() -> None:
    """Keep excluded columns and invalid-target rows in the original-data evidence."""
    rows = pd.DataFrame(
        {
            "x": range(39),
            "coded": [index % 2 for index in range(39)],
            "flag": [index % 2 == 0 for index in range(39)],
            "never": [np.nan] * 39,
            "tag": [f"id-{index}" for index in range(38)] + ["id-0"],
            "near": [f"near-{index}" for index in range(37)] + ["near-0", "near-1"],
            "boundary": [f"level-{index}" for index in range(20)] + [None] * 19,
            "tiny": [f"small-{index}" for index in range(19)] + [None] * 20,
            "target": pd.Series([None] + [0, 1] * 19, dtype="Int64"),
        }
    )
    frame = pd.concat([rows, rows.iloc[[1]]], ignore_index=True)
    report = build_analysis_report(
        frame,
        "target",
        "classification",
        categorical_features=["coded"],
        excluded_features=["tag", "near", "boundary", "tiny"],
        benchmark_path=None,
    )
    overview = report["overview"]
    assert overview["shape"] == [40, 9]
    assert overview["head"] == [
        {
            "x": index,
            "coded": index % 2,
            "flag": index % 2 == 0,
            "never": None,
            "tag": f"id-{index}",
            "near": f"near-{index}",
            "boundary": f"level-{index}",
            "tiny": f"small-{index}",
            "target": None if index == 0 else (index - 1) % 2,
        }
        for index in range(5)
    ]
    expected_schema = [
        ("x", "Numeric feature", 40, 39),
        ("coded", "Categorical feature (override)", 40, 2),
        ("flag", "Categorical feature", 40, 2),
        ("never", "Numeric feature", 0, 0),
        ("tag", "Excluded from feature analysis", 40, 38),
        ("near", "Excluded from feature analysis", 40, 37),
        ("boundary", "Excluded from feature analysis", 21, 20),
        ("tiny", "Excluded from feature analysis", 20, 19),
        ("target", "Target", 39, 2),
    ]
    for actual, (feature, role, present, unique) in zip(
        overview["schema"], expected_schema, strict=True
    ):
        expected = {
            "feature": feature,
            "dtype": str(column_series(frame, feature).dtype),
            "role": role,
            "non_null": present,
            "missing": 40 - present,
            "unique": unique,
            "memory_bytes": column_series(frame, feature).memory_usage(index=False, deep=True),
        }
        assert actual.keys() == expected.keys() | {"missing_pct", "unique_pct"}
        assert {key: actual[key] for key in expected} == expected
        assert isclose(actual["missing_pct"], (40 - present) * 2.5)
        assert isclose(actual["unique_pct"], 100 * unique / present if present else 0.0)
    quality = dict(overview["quality"])
    assert isclose(quality.pop("missing_pct"), 100 * 80 / 360)
    assert quality == {
        "missing_cells": 80,
        "duplicate_rows": 1,
        "constant_columns": ["never"],
        "identifier_candidates": ["tag", "boundary"],
        "all_missing_columns": ["never"],
        "columns_with_missing": ["never", "tiny", "boundary", "target"],
        "notes": [
            "Small sample: association estimates and MI rankings may be unstable.",
            "One or more predictors are entirely missing.",
        ],
    }
    assert [row["Feature"] for row in overview["describe"]] == list(frame.columns)
    assert all(next(iter(row)) == "Feature" and "index" not in row for row in overview["describe"])
    numeric = overview["describe"][0]
    assert (numeric["count"], numeric["50%"], numeric["max"]) == (40, 18.5, 38)
    assert isclose(numeric["mean"], 18.55)
    assert numeric["top"] is None
    distributions = report["distributions"]
    assert [row["dtype"] for row in distributions] == [str(dtype) for dtype in frame.dtypes]
    assert [
        (row["feature"], row["role"], row["kind"], row["count"], row["missing"])
        for row in distributions
    ] == [
        (
            feature,
            role,
            "numeric" if feature in {"x", "never"} else "categorical",
            present,
            40 - present,
        )
        for feature, role, present, _ in expected_schema
    ]
    assert {row["category"]: row["count"] for row in distributions[-1]["categories"]} == {
        "0": 20,
        "1": 19,
        "(Missing)": 1,
    }
    assert {row["Feature"] for row in overview["feature_quality"]} == {
        "x",
        "coded",
        "flag",
        "never",
    }
    associations = report["associations"]
    assert associations["summary"]["n_rows_used"] == 39
    assert {row["Feature"] for row in associations["feature_target"]} == {
        "x",
        "coded",
        "flag",
        "never",
    }
    assert len(associations["feature_feature"]) == 6


def test_recommendations_cover_multiclass_and_wide_data() -> None:
    """Exercise the high-dimensional and class-sensitive shortlist policies."""
    columns = [f"x{i}" for i in range(1001)]
    result = recommend("classification", 1000, len(columns), columns, [], [], 3, 10.0)
    assert "dimensionality" in result.primary_strategy
    assert any("multiclass" in item for item in result.encoding_guidance)
    assert any("feature count" in item for item in result.rationale)
    assert any("largest class" in item for item in result.rationale)


def test_empty_evidence_does_not_invent_leading_features() -> None:
    """Represent absent evidence without manufacturing feature rankings."""
    frame = pd.DataFrame({"x": range(8), "target": [0, 1] * 4})
    diagnostic = diagnose_and_recommend(frame, ["x"], "target", "classification")
    diagnostic.feature_report.drop(index=diagnostic.feature_report.index, inplace=True)
    recommendation = build_model_recommendation(diagnostic)
    assert recommendation["top_features_by_mutual_information"] == []
    assert recommendation["metric_evidence"] == []


def test_bounded_scan_with_sufficient_ranked_features_and_datetimes() -> None:
    """Prefer ranked predictors when they fill the configured pairwise budget."""
    frame = pd.DataFrame(
        {
            "x": range(24),
            "z": [1, 2, 3] * 8,
            "date": pd.to_datetime(["2025-01-01", "2025-01-02"] * 12),
            "target": [0, 1] * 12,
        }
    )
    evidence = diagnose(
        frame, ["x", "z", "date"], "target", "classification", max_pairwise_features=2
    )
    assert evidence.summary["pairwise_truncated"] is True
    assert len(evidence.summary["pairwise_features_evaluated"]) == 2
    assert any("Datetime columns" in note for note in evidence.summary["notes"])


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_diagnostic_feature_evidence_with_tied_ranks(
    task: TargetType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Report task-specific associations, tied ranks, and undefined support."""
    frame = pd.DataFrame(
        {
            "squared": [0, -1, -4, -9, -16, -25, -36, -49, 100],
            "kind": ["a"] * 3 + ["b"] * 5 + ["unlabeled"],
            "aux": [0, 1, 2, 3, 4, 5, 6, np.nan, 100],
            "unknown": [np.nan] * 8 + [100],
            "target": [*(range(8) if task == "regression" else [0] * 4 + [1] * 4), np.nan],
        }
    )
    original = frame.copy(deep=True)

    def known_mi(
        features: pd.DataFrame,
        target: pd.Series[Any],
        numeric: list[str],
        categorical: list[str],
        task_type: TargetType,
        neighbors: int,
        seed: int,
    ) -> dict[str, float]:
        """Supply tied MI estimates and an omitted estimate deterministically."""
        assert features.shape == (8, 4) and len(target) == 8
        assert features.index.tolist() == target.index.tolist() == list(range(8))
        assert numeric == ["squared", "aux", "unknown"] and categorical == ["kind"]
        assert (task_type, neighbors, seed) == (task, 2, 19)
        return {"squared": 0.1, "kind": 0.4, "aux": 0.4}

    monkeypatch.setattr("eda_studio.diagnostics.strategies.mutual_information_scores", known_mi)
    evidence = diagnose(
        frame,
        ["squared", "kind", "aux", "unknown"],
        "target",
        task,
        max_pairwise_features=2,
        high_cardinality_threshold=2,
        redundancy_threshold=0.9,
        n_neighbors=2,
        random_state=19,
    )
    regression = task == "regression"
    conditional_entropy = -(log(1 / 5) / 5 + 4 * log(4 / 5) / 5) * 5 / 8
    expected = pd.DataFrame(
        {
            "Feature": ["aux", "kind", "squared", "unknown"],
            "Type": ["Numeric", "Categorical", "Numeric", "Numeric"],
            "Missing Rate": [1 / 8, 0, 0, 1],
            "Cardinality": [7, 2, 8, 0],
            "Pearson r": [1, np.nan, -294 / sqrt(42 * 2226), np.nan]
            if regression
            else [np.nan] * 4,
            "Spearman rho": [1, np.nan, -1, np.nan] if regression else [np.nan] * 4,
            "Eta": [np.nan, sqrt(5 / 7), np.nan, np.nan]
            if regression
            else [sqrt(3 / 4), np.nan, sqrt(1568 / 2226), np.nan],
            "Bias-corrected Cramer's V": [
                np.nan,
                np.nan if regression else sqrt(8 / 15),
                np.nan,
                np.nan,
            ],
            "Theil's U (target | feature)": [
                np.nan,
                np.nan if regression else 1 - conditional_entropy / log(2),
                np.nan,
                np.nan,
            ],
            "Mutual Information (nats)": [0.4, 0.4, 0.1, np.nan],
            "MI Rank": [1, 1, 3, np.nan],
            "MI Percentile": [5 / 6, 5 / 6, 1 / 3, np.nan],
        }
    )
    pd.testing.assert_frame_equal(evidence.feature_report, expected, rtol=1e-12, atol=1e-12)
    summary = {key: value for key, value in evidence.summary.items() if key != "findings"}
    assert summary == {
        "target": "target",
        "target_type": task,
        "n_rows_used": 8,
        "n_rows_dropped_for_target": 1,
        "n_features": 4,
        "n_numeric_features": 3,
        "n_categorical_features": 1,
        "categorical_share": 0.25,
        "high_cardinality_threshold": 2,
        "high_cardinality_features": ["kind"],
        "class_count": None if regression else 2,
        "class_imbalance_ratio": None if regression else 1.0,
        "redundancy_threshold": 0.9,
        "n_pairs_evaluated": 1,
        "pairwise_truncated": True,
        "pairwise_features_evaluated": ["aux", "kind"],
        "n_pairs_flagged": 0,
        "notes": [
            "Small sample: association estimates and MI rankings may be unstable.",
            "One or more predictors are entirely missing.",
            "Pairwise report is truncated to the MI-ranked feature subset; it is not exhaustive.",
        ],
    }
    assert [row for row in evidence.summary["findings"] if "metric" not in row] == [
        {
            "code": "pairwise_truncated",
            "scope": "feature_pairs",
            "severity": "info",
            "support": 2,
            "reason": "Configured pairwise feature limit",
        },
        {
            "code": "undefined_mi",
            "scope": "unknown",
            "severity": "info",
            "support": 0,
            "reason": "Insufficient usable feature variation or support",
        },
    ]
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("feature", ["x", "category"])
def test_single_type_preprocessing(feature: str) -> None:
    """Benchmark numeric-only and categorical-only pipelines on real held-out folds."""
    from eda_studio.modeling.benchmarking import benchmark_candidates

    frame = pd.DataFrame({"x": range(24), "category": ["a", "b"] * 12, "target": [0, 1] * 12})
    benchmark = benchmark_candidates(
        frame, [feature], "target", "classification", cv_splits=2, tree_estimators=10
    )
    assert benchmark.summary["n_features"] == 1
    assert benchmark.summary["n_numeric_features"] == int(feature == "x")
    assert benchmark.summary["n_categorical_features"] == int(feature == "category")
    assert column_series(benchmark.scores, "Failed Folds").eq(0).all()


def test_missing_and_invalid_recommendation_evidence() -> None:
    """Represent explicitly absent numeric evidence and reject malformed numeric fields."""
    frame = pd.DataFrame({"x": range(8), "target": [0, 1] * 4})
    diagnostic = diagnose_and_recommend(frame, ["x"], "target", "classification")
    diagnostic.feature_report["MI Rank"] = pd.Series([None], dtype=object)
    result = build_model_recommendation(diagnostic)
    assert result["metric_evidence"][0]["mi_rank"] is None
    diagnostic.feature_report["MI Rank"] = pd.Series(["invalid"], dtype=object)
    with pytest.raises(TypeError, match="numeric association evidence"):
        build_model_recommendation(diagnostic)


def test_pairwise_metrics_follow_semantic_types_and_include_cutoff() -> None:
    """Check numeric, nominal and mixed associations on an exact balanced fixture."""
    frame = pd.DataFrame(
        {
            "x": [0, 0, 1, 1] * 4,
            "neg_x": [1, 1, 0, 0] * 4,
            "label": ["a", "a", "b", "b"] * 4,
            "subgroup": ["a1", "a2", "b1", "b2"] * 4,
            "target": [0, 1, 0, 1] * 4,
        }
    )
    report = diagnose(
        frame,
        ["x", "neg_x", "label", "subgroup"],
        "target",
        "classification",
        redundancy_threshold=1.0,
    )
    records = cast(list[dict[str, str | float | bool]], report.pair_report.to_dict("records"))
    pairs = {(record["Feature 1"], record["Feature 2"]): record for record in records}
    numeric = pairs["x", "neg_x"]
    assert numeric["Relationship"] == "Numeric\u2013numeric"
    assert numeric["Metric"] == "Pearson |r|"
    assert isclose(float(numeric["Association"]), 1.0)
    assert isclose(float(numeric["Pearson |r|"]), 1.0)
    assert isclose(float(numeric["Spearman |rho|"]), 1.0)
    mixed = pairs["x", "label"]
    assert mixed["Metric"] == "Eta"
    assert isclose(float(mixed["Association"]), 1.0)
    assert isclose(float(mixed["Eta"]), 1.0)
    assert bool(mixed["Flagged at threshold"])
    nominal = pairs["label", "subgroup"]
    assert nominal["Metric"] == "Bias-corrected Cramer's V"
    assert isclose(float(nominal["Theil U (Feature 1 | Feature 2)"]), 1.0)
    assert isclose(float(nominal["Theil U (Feature 2 | Feature 1)"]), 0.5)


def test_pairwise_evidence_orders_defined_scores_and_retains_undefined_pairs() -> None:
    """Rank pair evidence by association and leave inapplicable metrics unavailable."""
    frame = pd.DataFrame(
        {
            "x": range(8),
            "curve": [0, -1, -4, -9, -16, -25, -36, -49],
            "label": ["a"] * 4 + ["b"] * 4,
            "constant": [1.0] * 8,
            "target": [0, 1] * 4,
        }
    )
    report = diagnose(
        frame,
        ["x", "curve", "label", "constant"],
        "target",
        "classification",
        redundancy_threshold=0.9,
    )
    pairs = report.pair_report
    defined = pairs.iloc[:3].reset_index(drop=True)
    expected = pd.DataFrame(
        {
            "Feature 1": ["x", "x", "curve"],
            "Feature 2": ["curve", "label", "label"],
            "Relationship": [
                "Numeric\u2013numeric",
                "Categorical\u2013numeric",
                "Categorical\u2013numeric",
            ],
            "Metric": ["Spearman |rho|", "Eta", "Eta"],
            "Association": [1.0, sqrt(32 / 42), sqrt(1568 / 2226)],
            "Pearson |r|": [294 / sqrt(42 * 2226), np.nan, np.nan],
            "Spearman |rho|": [1.0, np.nan, np.nan],
            "Eta": [np.nan, sqrt(32 / 42), sqrt(1568 / 2226)],
            "Bias-corrected Cramer's V": [np.nan] * 3,
            "Theil U (Feature 2 | Feature 1)": [np.nan] * 3,
            "Theil U (Feature 1 | Feature 2)": [np.nan] * 3,
            "Flagged at threshold": [True, False, False],
        }
    )
    pd.testing.assert_frame_equal(defined, expected, atol=1e-12, rtol=1e-12)
    undefined = pairs.iloc[3:]
    assert set(column_series(undefined, "Feature 1")) == {"x", "curve", "label"}
    assert column_series(undefined, "Feature 2").tolist() == ["constant"] * 3
    assert column_series(undefined, "Association").isna().all()
    assert not column_series(undefined, "Flagged at threshold").any()
    assert report.summary["n_pairs_flagged"] == 1


@pytest.mark.parametrize(("rows", "small"), [(999, True), (1000, False)])
@pytest.mark.parametrize(("ratio", "imbalanced"), [(9.99, False), (10.0, True)])
def test_recommendations_respect_support_boundaries(
    rows: int, small: bool, ratio: float, imbalanced: bool
) -> None:
    """Keep shortlist, guidance and evidence aligned across the documented cutoffs."""
    categories = [f"level_{column}" for column in range(9)]
    result = recommend("classification", rows, 10, ["age"], categories, categories, 2, ratio)
    assert result.task_type == "classification"
    assert result.candidate_models[0].startswith("DummyClassifier")
    assert result.candidate_models[3].startswith("CatBoost with native")
    assert ("conservative tree ensemble" in result.primary_strategy) is small
    assert any("fewer than 1,000" in item for item in result.rationale) is small
    assert any("largest class" in item for item in result.rationale) is imbalanced
    cardinality = next(item for item in result.rationale if "High-cardinality" in item)
    assert "level_0" in cardinality and "level_7" in cardinality and "level_8" not in cardinality
    guidance = " ".join(result.encoding_guidance)
    assert "handle_unknown='ignore'" in guidance
    assert "positive class" in guidance and "macro-F1" not in guidance
    assert "within each training fold" in guidance


def test_numeric_regression_shortlist_at_the_dimensionality_boundary() -> None:
    """Cover a full-width design and retain interpretable regression baselines."""
    features = [f"numeric_{index}" for index in range(1000)]
    result = recommend("regression", 1000, len(features), features, [], [], None, None)
    assert result.candidate_models == [
        "DummyRegressor (sanity baseline)",
        "Ridge / ElasticNet",
        "ExtraTreesRegressor / RandomForestRegressor",
        "Gradient-boosted trees (CatBoost, LightGBM, or XGBoost)",
    ]
    assert result.primary_strategy.startswith("Start with regularized linear models")
    assert "dimensionality and leakage" in result.primary_strategy
    assert any("feature count is at least as large" in item for item in result.rationale)
    assert any(item.startswith("Scale numeric predictors") for item in result.encoding_guidance)
    assert any(
        item.startswith("For regression, report MAE/RMSE and R²")
        for item in result.encoding_guidance
    )
    assert any("univariate" in item and "interactions" in item for item in result.caveats)
    assert any(
        "MI is reported in nats" in item and "no universal" in item for item in result.caveats
    )
    assert any("Cramér's V and eta" in item and "causality" in item for item in result.caveats)


@pytest.mark.parametrize("high_cardinality", [False, True])
def test_classification_shortlist_distinguishes_nominal_support(high_cardinality: bool) -> None:
    """Recommend native category handling when cardinality warrants it."""
    categories = ["region"]
    cardinality = categories if high_cardinality else []
    result = recommend("classification", 1000, 2, ["numeric"], categories, cardinality, 2, 4.0)
    short_list = [
        "DummyClassifier (sanity baseline)",
        "Regularized Logistic Regression",
        "ExtraTreesClassifier / RandomForestClassifier",
        "Gradient-boosted trees (CatBoost, LightGBM, or XGBoost)",
    ]
    native = "CatBoost with native categorical handling (candidate to benchmark)"
    if high_cardinality:
        short_list.insert(3, native)
        assert "against CatBoost" in result.primary_strategy
    else:
        assert "gradient-boosted/tree-ensemble baseline" in result.primary_strategy
    assert result.candidate_models == short_list
    guidance = result.encoding_guidance
    assert any(item.startswith("Linear models: use OneHotEncoder") for item in guidance)
    assert any(item.startswith("CatBoost: pass categorical columns") for item in guidance)
    assert any(
        item.startswith("LightGBM: categorical columns") and "int32" in item for item in guidance
    )
    assert any(
        item.startswith("XGBoost: use pandas category dtype") and "enable_categorical=True" in item
        for item in guidance
    )
    assert any(
        item.startswith("For binary classification") and "PR-AUC" in item for item in guidance
    )
    assert any(
        item.startswith("Keep imputation, encoding, scaling, and feature selection")
        and "training fold" in item
        for item in guidance
    )


def test_column_profile_preserves_summary_values_and_sort_order() -> None:
    """Check numerical and nominal report fields with exact support and tie ordering."""
    frame = pd.DataFrame(
        {
            "steady": ["only"] * 5,
            "wide": [0.0, 1.0, 3.0, 8.0, 10.0],
            "sparse": [1.0, 5.0, np.nan, np.nan, np.nan],
            "one_level": ["z", None, "z", "z", "z"],
            "labels": ["blue", "blue", None, "red", "blue"],
            "missing": [np.nan] * 5,
        }
    )
    columns = [
        "Feature",
        "Type",
        "Missing Count",
        "Missing Rate",
        "Unique Values",
        "Unique Ratio",
        "Mean",
        "Std",
        "Min",
        "P25",
        "Median",
        "P75",
        "Max",
        "Most Frequent",
        "Most Frequent Count",
    ]
    expected = pd.DataFrame(
        [
            ["missing", "Numeric", 5, 1.0, 0, 0.0, *([np.nan] * 9)],
            [
                "sparse",
                "Numeric",
                3,
                0.6,
                2,
                0.4,
                3.0,
                sqrt(8),
                1.0,
                2.0,
                3.0,
                4.0,
                5.0,
                np.nan,
                np.nan,
            ],
            ["labels", "Categorical", 1, 0.2, 2, 0.4, *([np.nan] * 7), "blue", 3.0],
            ["one_level", "Categorical", 1, 0.2, 1, 0.2, *([np.nan] * 7), "z", 4.0],
            [
                "wide",
                "Numeric",
                0,
                0.0,
                5,
                1.0,
                4.4,
                sqrt(19.3),
                0.0,
                1.0,
                3.0,
                8.0,
                10.0,
                np.nan,
                np.nan,
            ],
            ["steady", "Categorical", 0, 0.0, 1, 0.2, *([np.nan] * 7), "only", 5.0],
        ],
        columns=pd.Index(columns),
    )
    actual = column_profile(frame, list(frame.columns), ["wide", "sparse", "missing"])
    pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-14, atol=0.0)


@pytest.mark.parametrize("dtype", ["float64", "Int64", "Float64"])
def test_column_profile_for_one_observed_value(dtype: str) -> None:
    """A singleton fills its observed fraction and has undefined sample deviation."""
    frame = pd.DataFrame({"value": pd.Series([7], dtype=dtype), "category": [None]})
    result = column_profile(frame, ["value", "category"], ["value"])
    assert column_series(result, "Unique Ratio").tolist() == [0.0, 1.0]
    assert column_series(result, "Std").isna().all()
    assert column_series(result, "Most Frequent Count").iloc[0] == 0


def test_numeric_distribution_reconciles_bins_and_finite_summary() -> None:
    """Check known quartiles, fences and sample deviation on five finite values."""
    values = pd.Series([0.0, 1, 2, 3, 20, np.inf, -np.inf, np.nan])
    data = distribution_for_column(values, is_target=True, task_type="regression", bins=2)
    assert data["kind"] == "numeric"
    assert data["count"] == 5
    assert data["missing"] == 1
    assert [(bucket["left"], bucket["right"], bucket["count"]) for bucket in data["bins"]] == [
        (0.0, 10.0, 4),
        (10.0, 20.0, 1),
    ]
    box = data["box"]
    assert [box[key] for key in ("min", "q1", "median", "q3", "max")] == [0, 1, 2, 3, 20]
    assert box["iqr"] == 2
    assert (box["lower_iqr_fence"], box["upper_iqr_fence"], box["iqr_outlier_count"]) == (-2, 6, 1)
    assert isclose(box["mean"], 5.2)
    assert isclose(box["std"], sqrt(69.7))
    assert box["skewness"] > 0
    assert box["kurtosis"] > 0


@pytest.mark.parametrize("scale", [1e-300, 1.0, 1e300])
def test_numeric_distribution_moments_keep_scale_and_shape(scale: float) -> None:
    """Verify sample dispersion in input units and invariant skew and kurtosis."""
    summary = distribution_for_column(
        pd.Series([-scale, 0.0, 0.0, scale, np.nan]),
        is_target=False,
        task_type="regression",
    )
    assert summary["count"] == 4 and summary["missing"] == 1
    assert sum(bin_data["count"] for bin_data in summary["bins"]) == 4
    box = summary["box"]
    assert box["mean"] == 0.0
    assert isclose(box["std"] / scale, sqrt(2 / 3), rel_tol=1e-12)
    assert box["skewness"] == 0.0
    assert isclose(box["kurtosis"], 1.5, rel_tol=1e-12)
    assert (box["min"], box["median"], box["max"]) == (-scale, 0.0, scale)


@pytest.mark.parametrize(("values", "skewness"), [([0.0, 1.0], None), ([0.0, 1.0, 2.0], 0.0)])
def test_numeric_distribution_requires_support_for_shape_statistics(
    values: list[float], skewness: float | None
) -> None:
    """Expose skewness after three observations and kurtosis only after four."""
    summary = distribution_for_column(pd.Series(values), is_target=False, task_type="regression")
    assert summary["box"]["skewness"] == skewness
    assert summary["box"]["kurtosis"] is None


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (
            [3.0],
            {
                "std": "insufficient_support",
                "skewness": "insufficient_support",
                "kurtosis": "insufficient_support",
            },
        ),
        ([3.0] * 4, {"skewness": "zero_variance", "kurtosis": "zero_variance"}),
    ],
)
def test_distribution_undefined_moments_have_reasons(
    values: list[float], expected: dict[str, str]
) -> None:
    """Distinguish zero dispersion from undefined normalized moments and sample spread."""
    summary = distribution_for_column(pd.Series(values), is_target=False, task_type="regression")
    assert summary["undefined"] == expected
    assert all(summary["box"][metric] is None for metric in expected)
    if len(values) > 1:
        assert summary["box"]["std"] == 0.0


def test_report_explains_undefined_associations_and_profile_support() -> None:
    """Disclose paired support and directional eligibility alongside genuine zero values."""
    frame = pd.DataFrame(
        {
            "constant": [1.0] * 4,
            "sparse": [np.nan, np.nan, np.nan, 3.0],
            "kind": ["a", "a", "b", "b"],
            "unique": ["a", "b", "c", "d"],
            "nominal_empty": pd.Series([None] * 4, dtype=object),
            "one_level": ["same"] * 4,
            "target": [0, 0, 1, 1],
        }
    )
    report = build_analysis_report(frame, "target", "classification", benchmark_path=None)
    associations = report["associations"]
    evidence = {
        (
            tuple(row["scope"]) if isinstance(row["scope"], list | tuple) else row["scope"],
            row["metric"],
        ): (row["code"], row["support"])
        for row in associations["summary"]["findings"]
        if "metric" in row
    }
    assert evidence["constant", "Eta"] == ("constant_numeric_response", 4)
    assert evidence["constant", "Mutual Information (nats)"] == ("constant_feature", 4)
    assert evidence["sparse", "Std"] == ("insufficient_support", 1)
    assert evidence["sparse", "Eta"] == ("insufficient_paired_support", 1)
    assert evidence["nominal_empty", "Most Frequent"] == ("no_observed_feature_values", 0)
    assert evidence["unique", "Bias-corrected Cramer's V"] == ("degenerate_corrected_table", 4)
    assert evidence["one_level", "Bias-corrected Cramer's V"] == ("insufficient_observed_levels", 4)
    assert evidence[("kind", "one_level"), "Theil U (Feature 2 | Feature 1)"] == (
        "zero_response_entropy",
        4,
    )
    nominal_pair = next(
        row
        for row in associations["feature_feature"]
        if (row["Feature 1"], row["Feature 2"]) == ("kind", "one_level")
    )
    assert nominal_pair["Theil U (Feature 2 | Feature 1)"] is None
    assert nominal_pair["Theil U (Feature 1 | Feature 2)"] == 0.0


def test_pair_report_preserves_nominal_association_and_empty_schema() -> None:
    """Check the corrected effect size for two identical binary groupings."""
    frame = pd.DataFrame(
        {"a": ["x", "x", "y", "y"] * 3, "b": ["n", "n", "m", "m"] * 3, "target": [0, 1] * 6}
    )
    pairs = diagnose(frame, ["a", "b"], "target", "classification").pair_report
    metric = "Bias-corrected Cramer's V"
    assert column_series(pairs, "Relationship").tolist() == ["Categorical\u2013categorical"]
    assert column_series(pairs, "Metric").tolist() == [metric]
    np.testing.assert_allclose(column_series(pairs, metric).to_numpy(dtype=float), [1.0])
    np.testing.assert_allclose(column_series(pairs, "Association").to_numpy(dtype=float), [1.0])
    empty = diagnose(frame, ["a"], "target", "classification").pair_report
    assert empty.empty
    assert list(empty.columns) == list(pairs.columns)


@pytest.mark.parametrize(("majority", "minority", "small"), [(180, 18, True), (182, 18, False)])
def test_diagnostic_notes_at_supported_thresholds(
    majority: int, minority: int, small: bool
) -> None:
    """Check the sample and imbalance advice where its published thresholds apply."""
    rows = majority + minority
    frame = pd.DataFrame(
        {
            "x": range(rows),
            "when": pd.date_range("2025-01-01", periods=rows),
            "target": [0] * majority + [1] * minority,
        }
    )
    result = diagnose(frame, ["x", "when"], "target", "classification", max_pairwise_features=2)
    notes = result.summary["notes"]
    assert (
        "Small sample: association estimates and MI rankings may be unstable." in notes
    ) is small
    assert (
        "Datetime columns are inferred as categorical; engineer time features before modelling."
        in notes
    )
    assert (
        "Class imbalance is substantial; accuracy alone is not an adequate evaluation metric."
        in notes
    )
    assert "One or more predictors are entirely missing." not in notes
    assert result.summary["pairwise_truncated"] is False
    assert result.summary["pairwise_features_evaluated"] == ["x", "when"]


def test_pair_scope_fills_unused_mi_slots_without_duplicate_features() -> None:
    """Keep two distinct predictors when only one has a defined MI estimate."""
    frame = pd.DataFrame(
        {"constant": [1] * 8, "signal": range(8), "empty": [np.nan] * 8, "target": [0, 1] * 4}
    )
    result = diagnose(
        frame, ["constant", "signal", "empty"], "target", "classification", max_pairwise_features=2
    )
    assert result.summary["pairwise_truncated"] is True
    assert result.summary["pairwise_features_evaluated"] == ["signal", "constant"]
    assert result.summary["n_pairs_evaluated"] == 1
    assert column_series(result.pair_report, "Feature 1").tolist() == ["signal"]
    assert column_series(result.pair_report, "Feature 2").tolist() == ["constant"]


def test_forced_categorical_distribution_preserves_totals_when_plotting_fewer_levels() -> None:
    """Retain all observed counts while grouping the visualization tail."""
    values = pd.Series([7, 7, 7, 7, 4, 4, 4, 9, np.nan, np.nan], dtype="Int64")
    data = distribution_for_column(
        values, is_target=False, task_type="regression", force_categorical=True, top_categories=2
    )
    assert (data["kind"], data["count"], data["missing"], data["unique"]) == (
        "categorical",
        8,
        2,
        3,
    )
    assert data["categories"] == [
        {"category": "7", "count": 4},
        {"category": "4", "count": 3},
        {"category": "(Missing)", "count": 2},
        {"category": "9", "count": 1},
    ]
    assert data["plot_categories"] == [
        {"category": "7", "count": 4},
        {"category": "4", "count": 3},
        {"category": "Other (2 levels)", "count": 3},
    ]


def test_categorical_distribution_keeps_literal_missing_labels_distinct() -> None:
    """Report user-supplied strings separately from absent observations."""
    values = pd.Series(["(Missing)", "(Missing)", "(Missing) (2)", None])
    data = distribution_for_column(values, is_target=False, task_type="classification")
    assert (data["count"], data["missing"], data["unique"]) == (3, 1, 2)
    assert {item["category"]: item["count"] for item in data["categories"]} == {
        "(Missing)": 2,
        "(Missing) (2)": 1,
        "(Missing) (3)": 1,
    }


def test_categorical_distribution_counts_distinct_values_with_equal_string_labels() -> None:
    """Render mixed types and genuine suffix-like labels without merging levels."""
    values = pd.Series([1, 1, "1", "1", "1", "1 (2)", None], dtype=object)
    data = distribution_for_column(values, is_target=False, task_type="classification")
    assert (data["count"], data["missing"], data["unique"]) == (6, 1, 3)
    assert {item["category"]: item["count"] for item in data["categories"]} == {
        "1": 2,
        "1 (2)": 1,
        "1 (3)": 3,
        "(Missing)": 1,
    }


def test_categorical_distribution_keeps_literal_other_label_distinct() -> None:
    """Generate a unique plotting label for the combined tail."""
    values = pd.Series(["Other (2 levels)"] * 4 + ["common"] * 3 + ["q", "r"])
    data = distribution_for_column(
        values, is_target=False, task_type="classification", top_categories=2
    )
    assert data["plot_categories"] == [
        {"category": "Other (2 levels)", "count": 4},
        {"category": "common", "count": 3},
        {"category": "Other (2 levels) (2)", "count": 2},
    ]


@pytest.fixture
def ranked_regression_report() -> DiagnosticReport:
    """Create an unsorted diagnostic report with a monotone signal and missingness."""
    names = [f"f{i}" for i in range(9)]
    features = pd.DataFrame(
        {
            "Feature": [*names, "undefined"],
            "Type": ["Numeric"] * 10,
            "Mutual Information (nats)": [i / 10 for i in range(9)] + [np.nan],
            "MI Rank": [9 - i for i in range(9)] + [np.nan],
            "Missing Rate": [0.1] * 10,
            "Pearson r": [0.5] * 8 + [-0.3, np.nan],
            "Spearman rho": [0.5] * 8 + [-0.9, np.nan],
        }
    )
    pairs = pd.DataFrame(
        {
            "Feature 1": ["f8"] * 18,
            "Feature 2": [f"candidate_{i:02d}" for i in range(18)],
            "Relationship": ["Numeric pair"] * 18,
            "Metric": ["Pearson |r|"] * 18,
            "Association": [0.95] * 18,
            "Flagged at threshold": [False] + [True] * 17,
        }
    )
    missing = pd.DataFrame({"Feature": ["f7", "f8", "f4"], "Missing Rate": [0.29, 0.30, 0.75]})
    return DiagnosticReport(
        feature_report=features,
        pair_report=pairs,
        column_report=missing,
        summary={"target_type": "regression", "pairwise_truncated": True},
        recommendation=recommend("regression", 1024, 10, names, [], [], None, None),
    )


def test_recommendation_links_ranked_evidence_and_available_benchmark(
    ranked_regression_report: DiagnosticReport,
) -> None:
    """Expose leading evidence and only the first candidate's existing validation results."""
    diagnostic = ranked_regression_report
    feature_source = diagnostic.feature_report.copy(deep=True)
    shortlist = diagnostic.recommendation.candidate_models.copy()
    benchmark = {
        "summary": {"primary_metric": "Mean RMSE", "selection_warning": "Use held-out evaluation."},
        "scores": [
            {
                "Model": "Ridge",
                "Mean RMSE": 0.8,
                "Train-CV Gap RMSE": 0.1,
                "Train-CV Gap MAE": None,
            },
            {"Model": "Dummy", "Mean RMSE": 2.1, "Train-CV Gap RMSE": 1.1},
        ],
    }

    report = build_model_recommendation(diagnostic, benchmark)

    assert report["task_type"] == "regression"
    assert report["benchmark_available"] is True
    assert report["benchmark"] == benchmark
    assert report["existing_cv_leader"] == {
        "model": "Ridge",
        "metric": "Mean RMSE",
        "value": 0.8,
        "train_cv_gaps": {"RMSE": 0.1, "MAE": None},
    }
    assert report["cv_interpretation"] == "Use held-out evaluation."
    assert "Ridge currently leads on Mean RMSE (0.8)" in report["cv_based_guidance"]
    top = report["top_features_by_mutual_information"]
    assert [item["feature"] for item in top] == [f"f{i}" for i in range(8, 0, -1)]
    assert top[0] == {
        "feature": "f8",
        "type": "Numeric",
        "mutual_information_nats": 0.8,
        "mi_rank": 1.0,
        "missing_rate": 0.1,
    }
    assert report["metric_evidence"][0]["type_specific_metrics"] == {
        "Pearson r": -0.3,
        "Spearman rho": -0.9,
    }
    assert report["candidate_models"][2].startswith("Spline / GAM")
    assert report["high_missing_features"] == ["f8", "f4"]
    pairs = report["redundant_feature_pairs"]
    assert [pair["feature_2"] for pair in pairs] == [f"candidate_{i:02d}" for i in range(1, 16)]
    assert pairs[0] == {
        "feature_1": "f8",
        "feature_2": "candidate_01",
        "relationship": "Numeric pair",
        "metric": "Pearson |r|",
        "association": 0.95,
    }
    rationale = report["rationale"]
    assert any("Missingness is at least 30% in: f8, f4." in item for item in rationale)
    assert any(
        "Spearman magnitude exceeds Pearson magnitude for: f8." in item for item in rationale
    )
    assert any("RMSE=0.1" in item and "MAE=" not in item for item in rationale)
    assert any("scan is not exhaustive" in item for item in rationale)
    pd.testing.assert_frame_equal(diagnostic.feature_report, feature_source)
    assert diagnostic.recommendation.candidate_models == shortlist


def test_recommendation_keeps_missing_scores_absent_from_type_specific_metrics(
    ranked_regression_report: DiagnosticReport,
) -> None:
    """Keep missing estimates null while retaining the feature for investigation."""
    diagnostic = ranked_regression_report
    diagnostic.feature_report = diagnostic.feature_report.tail(1)
    report = build_model_recommendation(diagnostic)
    top = report["top_features_by_mutual_information"]
    assert top == [
        {
            "feature": "undefined",
            "type": "Numeric",
            "mutual_information_nats": None,
            "mi_rank": None,
            "missing_rate": 0.1,
        }
    ]
    assert report["metric_evidence"][0]["type_specific_metrics"] == {}
    assert report["benchmark_available"] is False
    assert report["existing_cv_leader"] is None
    assert report["benchmark"] is None
    assert report["candidate_models"] == diagnostic.recommendation.candidate_models


@pytest.mark.parametrize(
    ("model", "score"),
    [
        ("Ridge", None),
        ("Ridge", True),
        ("Ridge", "0.5"),
        ("Ridge", float("inf")),
        ("Ridge", float("nan")),
        ("", 0.5),
        (None, 0.5),
    ],
)
def test_recommendation_withholds_unusable_cv_leader(
    ranked_regression_report: DiagnosticReport, model: object, score: object
) -> None:
    """Keep the attached evidence visible when it cannot substantiate a leader."""
    benchmark = {
        "scores": [{"Model": model, "Mean RMSE": score, "Failed Folds": 5}],
        "summary": {"primary_metric": "Mean RMSE"},
    }
    report = build_model_recommendation(ranked_regression_report, benchmark)
    assert report["benchmark_available"] is True
    assert report["benchmark"] == benchmark
    assert report["existing_cv_leader"] is None
    assert "no usable leading score" in report["cv_interpretation"]
    assert "no empirical ranking" in report["cv_based_guidance"]


def test_recommendation_distinguishes_zero_scores_from_unusable_gaps(
    ranked_regression_report: DiagnosticReport,
) -> None:
    """Report a perfect validation score without formatting malformed gap values."""
    benchmark = {
        "scores": [
            {
                "Model": "Ridge",
                "Mean RMSE": 0,
                "Train-CV Gap RMSE": 0.0,
                "Train-CV Gap MAE": "unavailable",
                "Train-CV Gap R2": None,
            }
        ],
        "summary": {"primary_metric": "Mean RMSE"},
    }
    report = build_model_recommendation(ranked_regression_report, benchmark)
    assert report["benchmark"] == benchmark
    assert report["existing_cv_leader"] == {
        "model": "Ridge",
        "metric": "Mean RMSE",
        "value": 0,
        "train_cv_gaps": {"RMSE": 0.0, "MAE": None, "R2": None},
    }
    assert "Ridge currently leads on Mean RMSE (0)" in report["cv_based_guidance"]
    gap_note = next(note for note in report["rationale"] if "held-out-fold gaps" in note)
    assert "RMSE=0" in gap_note and "MAE=" not in gap_note and "R2=" not in gap_note


@pytest.mark.parametrize(
    ("rows", "metric"),
    [([], "Mean RMSE"), ([{"Model": "Ridge", "": 0}], "")],
)
def test_recommendation_requires_candidates_and_a_named_primary_metric(
    ranked_regression_report: DiagnosticReport, rows: list[dict[str, object]], metric: str
) -> None:
    """Avoid reporting a leader from empty score rows or an unnamed metric."""
    artifact = {"scores": rows, "summary": {"primary_metric": metric}}
    recommendation = build_model_recommendation(ranked_regression_report, artifact)
    assert recommendation["benchmark"] == artifact
    assert recommendation["existing_cv_leader"] is None
    assert "no empirical ranking" in recommendation["cv_based_guidance"]


def test_empty_numeric_profile_explains_every_missing_summary() -> None:
    """Expose all unavailable numeric summaries with zero support in the public report."""
    frame = pd.DataFrame({"observed": range(6), "empty": [np.nan] * 6, "target": [0, 1] * 3})
    report = build_analysis_report(frame, "target", "classification", benchmark_path=None)
    findings = report["associations"]["summary"]["findings"]
    unavailable = [item for item in findings if item.get("code") == "no_observed_feature_values"]
    assert unavailable == [
        {
            "scope": "empty",
            "metric": metric,
            "severity": "info",
            "code": "no_observed_feature_values",
            "support": 0,
        }
        for metric in (
            "Mutual Information (nats)",
            "Mean",
            "Std",
            "Min",
            "P25",
            "Median",
            "P75",
            "Max",
        )
    ]


def test_distribution_fences_are_inclusive_and_histogram_labels_match_edges() -> None:
    """Use known quartiles to distinguish exact fence values from outliers."""
    result = distribution_for_column(
        pd.Series([-3, 0, 1, 2, 5]), is_target=False, task_type="regression"
    )
    box = result["box"]
    assert (box["lower_iqr_fence"], box["upper_iqr_fence"]) == (-3, 5)
    assert box["iqr_outlier_count"] == 0
    assert result["bins"] == [
        {"left": -3.0, "right": 1.0, "count": 2, "label": "-3 \u2013 1"},
        {"left": 1.0, "right": 5.0, "count": 3, "label": "1 \u2013 5"},
    ]
    pair = distribution_for_column(pd.Series([0, 2]), is_target=False, task_type="regression")
    assert len(pair["bins"]) == 1
    assert isclose(pair["box"]["std"], sqrt(2))
    asymmetric = distribution_for_column(
        pd.Series([0, 1, 1, 1, 1]), is_target=False, task_type="regression"
    )
    assert asymmetric["undefined"] == {}
    assert asymmetric["box"]["skewness"] < 0


def test_distribution_display_limits_preserve_observation_counts() -> None:
    """Keep the full nominal inventory while grouping only the plotted tail."""
    numeric = distribution_for_column(
        pd.Series(range(625)), is_target=False, task_type="regression"
    )
    assert len(numeric["bins"]) == 24
    assert sum(item["count"] for item in numeric["bins"]) == 625
    nominal = distribution_for_column(
        pd.Series([f"level{i}" for i in range(32)]), is_target=False, task_type="classification"
    )
    assert len(nominal["categories"]) == 32
    assert nominal["plot_categories"] == [
        *nominal["categories"][:30],
        {"category": "Other (2 levels)", "count": 2},
    ]


def test_cardinality_excludes_missing_and_singleton_class_counts() -> None:
    """Count observed levels at the default cutoff and keep a one-row minority class."""
    frame = pd.DataFrame(
        {
            "below": [str(i % 29) for i in range(30)] + [None],
            "at": [str(i) for i in range(30)] + [None],
            "target": [0] * 30 + [1],
        }
    )
    result = diagnose(
        frame, ["below", "at"], "target", "classification", n_neighbors=1, redundancy_threshold=0.0
    )
    assert result.summary["high_cardinality_threshold"] == 30
    assert result.summary["high_cardinality_features"] == ["at"]
    assert result.summary["class_imbalance_ratio"] == 30.0
    assert result.summary["redundancy_threshold"] == 0.0


def test_regression_findings_distinguish_minimum_support_and_constant_inputs() -> None:
    """Explain unavailable correlations at two and three pairs without flagging valid results."""
    frame = pd.DataFrame(
        {
            "signal": [0, 1, 2, 3, 4, 5],
            "constant": [7, 7, 7, np.nan, np.nan, np.nan],
            "sparse": [1, 2, np.nan, np.nan, np.nan, np.nan],
            "category": ["x", "y", None, None, None, None],
            "target": [3, 3, 4, 5, 6, 7],
        }
    )
    result = diagnose(frame, ["signal", "constant", "sparse", "category"], "target", "regression")
    findings = result.summary["findings"]
    for scope, code, support, metrics in [
        ("constant", "constant_input", 3, ("Pearson r", "Spearman rho")),
        ("sparse", "insufficient_paired_support", 2, ("Pearson r", "Spearman rho")),
        ("category", "constant_numeric_response", 2, ("Eta",)),
        (("signal", "constant"), "constant_input", 3, ("Pearson |r|", "Spearman |rho|")),
        (("signal", "sparse"), "insufficient_paired_support", 2, ("Pearson |r|", "Spearman |rho|")),
    ]:
        observed = [
            item for item in findings if item["scope"] == scope and item.get("metric") in metrics
        ]
        assert observed == [
            {"scope": scope, "code": code, "support": support, "metric": metric, "severity": "info"}
            for metric in metrics
        ]
    assert not any(item["scope"] == "signal" for item in findings)


def test_nonfinite_correlation_is_distinct_from_constant_and_valid_rank_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Report a failed Pearson estimate separately when both variables have two levels."""
    from types import SimpleNamespace

    def undefined(*args: object) -> SimpleNamespace:
        """Simulate a nonfinite library statistic on an otherwise eligible pair."""
        return SimpleNamespace(statistic=np.nan)

    monkeypatch.setattr("eda_studio.diagnostics.associations.pearsonr", undefined)
    frame = pd.DataFrame({"x": [1, 2] * 4, "target": [3, 4] * 4})
    result = diagnose(frame, ["x"], "target", "regression")
    assert result.summary["n_pairs_flagged"] == 0
    assert isclose(float(result.feature_report.iloc[0]["Spearman rho"]), 1.0)
    assert result.summary["findings"] == [
        {
            "scope": "x",
            "code": "nonfinite_association",
            "support": 8,
            "metric": "Pearson r",
            "severity": "info",
        }
    ]


def test_regression_defaults_use_only_valid_targets_and_reproducible_mi_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pass the documented estimator settings and aligned rows after numeric target coercion."""
    settings: list[tuple[object, object]] = []

    def estimate(matrix: object, target: object, **options: object) -> list[float]:
        """Record the actual estimator boundary and supply one score for the sole predictor."""
        np.testing.assert_array_equal(matrix, [[0], [1], [3], [5], [6]])
        np.testing.assert_array_equal(target, [10, 11, 13, 15, 16])
        settings.append((options["n_neighbors"], options["random_state"]))
        return [0.25]

    monkeypatch.setattr("sklearn.feature_selection.mutual_info_regression", estimate)
    frame = pd.DataFrame(
        {"x": range(7), "target": ["10", "11", "invalid", "13", "-inf", "15", "16"]}
    )
    result = diagnose(frame, ["x"], "target", "regression")
    assert result.summary["n_rows_dropped_for_target"] == 2
    assert settings == [(3, 42)]


def test_regression_information_preserves_equal_targets_across_precision() -> None:
    """Identical observations and tie-breaking seeds give the same MI across input precisions."""
    values = np.random.default_rng(0).integers(0, 6, size=32)
    features = pd.DataFrame({"x": values})

    def score(dtype: str) -> float:
        """Evaluate exactly representable integer observations stored in the specified dtype."""
        target = pd.Series(values, dtype=dtype)
        return mutual_information_scores(features, target, ["x"], [], "regression", 3, 42)["x"]

    reference = score("float64")
    assert reference > 0
    assert isclose(score("Float32"), reference)
    assert isclose(score("float16"), reference)


def test_single_observation_overview_reports_all_cells_missing() -> None:
    """A one-cell original-data summary counts the sole missing cell as 100 percent."""
    diagnostic = DiagnosticReport(
        feature_report=pd.DataFrame(),
        pair_report=pd.DataFrame(),
        column_report=pd.DataFrame(),
        summary={},
        recommendation=recommend("regression", 1, 0, [], [], [], None, None),
    )
    report, *_ = overview(
        pd.DataFrame({"y": [float("nan")]}), "y", "regression", [], [], diagnostic
    )
    assert report["quality"]["missing_cells"] == 1
    assert report["quality"]["missing_pct"] == report["schema"][0]["missing_pct"] == 100.0
