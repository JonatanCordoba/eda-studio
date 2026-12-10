"""Check evidence shown to users when selecting experiments from diagnostics."""

import pandas as pd
import pytest

from eda_studio.contracts import DiagnosticReport, Recommendation
from eda_studio.modeling.recommendations import build_model_recommendation, recommend


def diagnostic() -> DiagnosticReport:
    """Construct distinct ranked, missing and redundant features around display limits."""
    return DiagnosticReport(
        feature_report=pd.DataFrame(
            [
                {
                    "Feature": f"x{i}",
                    "Type": "numeric",
                    "Mutual Information (nats)": i / 10,
                    "MI Rank": 11 - i,
                    "Missing Rate": i / 100,
                    "Pearson r": 0.3,
                    "Spearman rho": -0.3 if i == 10 else -0.5,
                    "Eta": None,
                }
                for i in range(1, 11)
            ]
        ),
        pair_report=pd.DataFrame(
            [
                {
                    "Feature 1": f"a{i}",
                    "Feature 2": f"b{i}",
                    "Relationship": "numeric-numeric",
                    "Metric": "Pearson r",
                    "Association": -0.9,
                    "Flagged at threshold": i > 0,
                }
                for i in range(17)
            ]
        ),
        column_report=pd.DataFrame(
            {"Feature": [f"m{i}" for i in range(10)], "Missing Rate": [0.299, 0.30] + [0.5] * 8}
        ),
        summary={"target_type": "regression", "pairwise_truncated": True},
        recommendation=Recommendation(
            "regression",
            "Compare baselines",
            ["linear", "tree", "other"],
            ["Scale"],
            ["Initial evidence"],
            ["Check leakage"],
        ),
    )


def test_ranked_evidence_and_display_boundaries() -> None:
    """Rank before limiting, retain signed associations and distinguish equal magnitudes."""
    source = diagnostic()
    result = build_model_recommendation(source)
    expected = [
        {
            "feature": f"x{i}",
            "type": "numeric",
            "mutual_information_nats": i / 10,
            "mi_rank": 11 - i,
            "missing_rate": i / 100,
        }
        for i in range(10, 2, -1)
    ]
    assert result["top_features_by_mutual_information"] == expected
    assert result["metric_evidence"] == [
        {
            **item,
            "type_specific_metrics": {"Pearson r": 0.3, "Spearman rho": -0.3 if i == 0 else -0.5},
        }
        for i, item in enumerate(expected)
    ]
    assert result["redundant_feature_pairs"] == [
        {
            "feature_1": f"a{i}",
            "feature_2": f"b{i}",
            "relationship": "numeric-numeric",
            "metric": "Pearson r",
            "association": -0.9,
        }
        for i in range(1, 16)
    ]
    assert result["high_missing_features"] == [f"m{i}" for i in range(1, 10)]
    assert result["task_type"] == "regression"
    assert result["primary_strategy"] == "Compare baselines"
    assert result["encoding_guidance"] == ["Scale"]
    assert result["caveats"] == ["Check leakage"]
    assert result["candidate_models"] == [
        "linear",
        "tree",
        "Spline / GAM-augmented regression baseline (candidate to validate)",
        "other",
    ]
    assert source.recommendation.candidate_models == ["linear", "tree", "other"]
    initial, signal, shape, missing, limit = result["rationale"]
    assert initial == "Initial evidence"
    assert "x10 (MI=1 nats); x9 (MI=0.9 nats); x8 (MI=0.8 nats)." in signal
    assert "x9, x8, x7, x6, x5." in shape
    assert "m1, m2, m3, m4, m5, m6, m7, m8." in missing
    assert "Investigate its mechanism and fit imputers within each training fold." in missing
    assert "Inspect scatterplots and residual patterns" in shape
    assert "Use these as investigation priorities" in signal
    assert "not exhaustive" in limit
    assert result["benchmark_available"] is False
    assert result["existing_cv_leader"] is result["benchmark"] is None
    assert result["cv_interpretation"].startswith(
        "No matching cross-validation results are attached."
    )
    assert result["cv_based_guidance"].startswith("No prior CV metrics are attached")
    assert "no training or CV" in result["analysis_mode"]
    assert result["confidence"] == "Exploratory — not a model winner"
    for topic, step in zip(
        [
            "prediction timestamp",
            "deployment split",
            "dummy baseline",
            "cost of errors",
            "untouched test set",
        ],
        result["next_steps"],
        strict=True,
    ):
        assert topic in step


def test_prior_results_keep_zero_and_report_only_available_gaps() -> None:
    """Preserve the published leader, custom warning and missing versus zero gap values."""
    prior = {
        "summary": {"primary_metric": "MAE", "selection_warning": "Grouped folds only"},
        "scores": [
            {
                "Model": "linear",
                "MAE": 0,
                "Train-CV Gap MAE": 0.0,
                "Train-CV Gap R2": None,
                "Train-CV Gap RMSE": 0.125,
                "Other": 42,
            },
            {"Model": "tree", "MAE": 1},
        ],
    }
    result = build_model_recommendation(diagnostic(), prior)
    assert result["benchmark_available"] is True
    assert result["benchmark"] == prior
    assert result["existing_cv_leader"] == {
        "model": "linear",
        "metric": "MAE",
        "value": 0,
        "train_cv_gaps": {"MAE": 0.0, "R2": None, "RMSE": 0.125},
    }
    assert result["cv_interpretation"] == "Grouped folds only"
    assert "linear currently leads on MAE (0)" in result["cv_based_guidance"]
    assert (
        "Review training-to-CV gaps, fold variability and an untouched test set"
        in result["cv_based_guidance"]
    )
    gap = next(line for line in result["rationale"] if "held-out-fold gaps" in line)
    assert "MAE=0, RMSE=0.125." in gap
    assert "R2" not in gap


@pytest.mark.parametrize(
    "metric,model,score",
    [
        ("", "linear", 1),
        (1, "linear", 1),
        ("MAE", "", 1),
        ("MAE", 1, 1),
        ("MAE", "linear", True),
        ("MAE", "linear", float("inf")),
        ("MAE", "linear", None),
    ],
)
def test_unusable_leader_does_not_promote_runner_up(
    metric: object, model: object, score: object
) -> None:
    """Keep attached evidence visible without claiming an unsupported winner."""
    prior = {
        "summary": {"primary_metric": metric},
        "scores": [{"Model": model, "MAE": score}, {"Model": "tree", "MAE": 1}],
    }
    result = build_model_recommendation(diagnostic(), prior)
    assert result["benchmark"] == prior
    assert result["benchmark_available"] is True
    assert result["existing_cv_leader"] is None
    assert (
        result["cv_interpretation"]
        == "The attached cross-validation results contain no usable leading score."
    )
    assert result["cv_based_guidance"].startswith(
        "Use the feature evidence to shortlist candidates."
    )
    assert result["cv_based_guidance"].endswith("no empirical ranking.")


@pytest.mark.parametrize("count", [8, 9])
def test_shortlist_limits_and_class_imbalance(count: int) -> None:
    """Distinguish the exact display cap from overflow at the imbalance threshold."""
    names = [f"region{i}" for i in range(count)]
    result = recommend("classification", 1000, count, [], names, names, 3, 10.0)
    assert result.primary_strategy.startswith(
        "Benchmark a regularized linear baseline against CatBoost"
    )
    assert result.candidate_models[3].startswith("CatBoost with native categorical handling")
    assert any(
        line.startswith("For multiclass classification, include macro-F1")
        for line in result.encoding_guidance
    )
    assert result.rationale[0].startswith("This is an exploratory shortlist")
    assert result.rationale[1].startswith("Compare a regularized linear baseline")
    displayed = ", ".join(names[:8]) + (" …" if count > 8 else "")
    assert result.rationale[2].startswith(
        f"High-cardinality categorical columns were found: {displayed}."
    )
    assert result.rationale[3].startswith("The largest class is about 10.0\u00d7 the smallest")
    assert len(result.rationale) == 4
    for message, prefix in zip(
        result.caveats,
        [
            "Association and MI scores are univariate",
            "MI is reported in nats",
            "Cramér's V and eta are descriptive",
            "Model performance depends on the split strategy",
            "Tabular neural networks should be considered only after",
        ],
        strict=True,
    ):
        assert message.startswith(prefix)


@pytest.mark.parametrize(
    "rows,features,primary",
    [
        (999, 999, "Start with a regularized linear baseline"),
        (1000, 1000, "Start with regularized linear models"),
        (1000, 999, "Benchmark a regularized linear baseline against a gradient-boosted"),
    ],
)
def test_shortlist_priority_at_size_boundaries(rows: int, features: int, primary: str) -> None:
    """Check strategy precedence and independent explanations at both size cutoffs."""
    result = recommend(
        "classification", rows, features, [f"x{i}" for i in range(features)], [], [], 2, 9.99
    )
    assert result.primary_strategy.startswith(primary)
    assert any(s.startswith("The dataset has fewer than 1,000") for s in result.rationale) == (
        rows < 1000
    )
    assert any(s.startswith("The feature count is at least") for s in result.rationale) == (
        features >= rows
    )
    assert not any("largest class" in s for s in result.rationale)


def test_nominal_evidence_keeps_direction_and_undefined_values_separate() -> None:
    """Retain a measured zero and directional nominal evidence without inventing MI."""
    source = diagnostic()
    source.summary = {"target_type": "classification"}
    source.recommendation.task_type = "classification"
    source.pair_report = pd.DataFrame()
    source.column_report = pd.DataFrame()
    source.feature_report = pd.DataFrame(
        [
            {
                "Feature": "region",
                "Type": "Categorical",
                "Mutual Information (nats)": float("nan"),
                "Bias-corrected Cramer's V": 0.2,
                "Theil's U (target | feature)": 0.4,
            },
            {"Feature": "amount", "Type": "Numeric", "Mutual Information (nats)": 0.1, "Eta": 0.0},
        ]
    )
    result = build_model_recommendation(source, {})
    assert result["redundant_feature_pairs"] == []
    assert result["benchmark"] == {"summary": {}, "scores": []}
    assert result["existing_cv_leader"] is None
    assert result["metric_evidence"] == [
        {
            "feature": "amount",
            "type": "Numeric",
            "mutual_information_nats": 0.1,
            "mi_rank": None,
            "missing_rate": None,
            "type_specific_metrics": {"Eta": 0.0},
        },
        {
            "feature": "region",
            "type": "Categorical",
            "mutual_information_nats": None,
            "mi_rank": None,
            "missing_rate": None,
            "type_specific_metrics": {
                "Bias-corrected Cramer's V": 0.2,
                "Theil's U (target | feature)": 0.4,
            },
        },
    ]
    assert result["rationale"][-1].startswith(
        "The strongest marginal feature\u2013target dependence estimates are: amount (MI=0.1 nats); region."
    )


def test_existing_scores_without_custom_warning_require_independent_validation() -> None:
    """Carry the default selection warning when a prior experiment omitted its own."""
    prior = {"summary": {"primary_metric": "RMSE"}, "scores": [{"Model": "ridge", "RMSE": 1.25}]}
    result = build_model_recommendation(diagnostic(), prior)
    assert result["cv_interpretation"].startswith(
        "Previously generated baseline CV results are descriptive"
    )
    assert "untouched validation data" in result["cv_interpretation"]
    assert result["cv_based_guidance"].startswith(
        "Among the previously evaluated fixed baselines, ridge"
    )
    assert not any("held-out-fold gaps" in line for line in result["rationale"])


def test_equal_correlation_magnitudes_do_not_suggest_a_shape_model() -> None:
    """Keep the original shortlist when opposite signs have equal magnitudes."""
    source = diagnostic()
    source.feature_report["Spearman rho"] = -0.3
    source.summary["pairwise_truncated"] = False
    result = build_model_recommendation(source)
    assert result["candidate_models"] == source.recommendation.candidate_models
    assert not any(
        "Spearman magnitude" in reason or "not exhaustive" in reason
        for reason in result["rationale"]
    )


def test_absent_missing_rates_do_not_flag_features() -> None:
    """Keep unmeasured missingness out of the high-missingness recommendation."""
    source = diagnostic()
    source.column_report = pd.DataFrame({"Feature": ["x1", "x2"]})
    result = build_model_recommendation(source)
    assert result["high_missing_features"] == []
    assert not any("fit imputers" in line for line in result["rationale"])


def test_overview_without_optional_notes_retains_measured_missingness() -> None:
    """Report the measured missing fraction even when the diagnostic has no notes."""
    from eda_studio.application import diagnose_and_recommend
    from eda_studio.diagnostics.profiling import overview

    frame = pd.DataFrame({"x1": [1.0, None, 3.0, 4.0], "target": [0, 1, 2, 3]})
    source = diagnose_and_recommend(frame, ["x1"], "target", "regression", n_neighbors=1)
    source.summary.pop("notes", None)
    summary, _, _, _ = overview(frame, "target", "regression", None, [], source)
    quality = summary["quality"]
    assert quality["notes"] == []
    assert quality["missing_cells"] == 1
    assert quality["missing_pct"] == 12.5
    assert quality["columns_with_missing"] == ["x1"]
