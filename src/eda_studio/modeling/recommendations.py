"""Modeling recommendations for EDA Studio."""

from __future__ import annotations

from math import isfinite, isnan
from typing import Any, SupportsFloat, SupportsIndex, cast

import pandas as pd

from eda_studio.contracts import DiagnosticReport, Recommendation, TargetType
from eda_studio.data.schema import column_names, column_series, require_frame


def recommend(
    target_type: TargetType,
    n_rows: int,
    n_features: int,
    numeric_cols: list[str],
    categorical_cols: list[str],
    high_cardinality_cols: list[str],
    class_count: int | None,
    imbalance_ratio: float | None,
) -> Recommendation:
    """Choose a transparent fixed shortlist from diagnostic evidence."""
    n_cats = len(categorical_cols)
    has_cats = n_cats > 0
    is_small = n_rows < 1_000
    high_dimensional = n_features >= n_rows

    if target_type == "classification":
        candidates = [
            "DummyClassifier (sanity baseline)",
            "Regularized Logistic Regression",
            "ExtraTreesClassifier / RandomForestClassifier",
            "Gradient-boosted trees (CatBoost, LightGBM, or XGBoost)",
        ]
    else:
        candidates = [
            "DummyRegressor (sanity baseline)",
            "Ridge / ElasticNet",
            "ExtraTreesRegressor / RandomForestRegressor",
            "Gradient-boosted trees (CatBoost, LightGBM, or XGBoost)",
        ]

    if has_cats and high_cardinality_cols:
        candidates.insert(3, "CatBoost with native categorical handling (candidate to benchmark)")

    rationale = _base_rationale(high_dimensional, is_small, high_cardinality_cols, imbalance_ratio)

    encoding: list[str] = []
    if has_cats:
        encoding.extend(
            [
                "Linear models: use OneHotEncoder(handle_unknown='ignore'); consider min_frequency/max_categories to group rare levels.",
                "CatBoost: pass categorical columns as categorical features; do not assume a separate ordinal encoding is appropriate.",
                "LightGBM: categorical columns need integer category codes (non-negative int32-compatible values) or pandas categorical dtypes.",
                "XGBoost: use pandas category dtype with enable_categorical=True and a supported tree method; preserve categorical metadata when saving the model.",
            ]
        )
    else:
        encoding.append(
            "Scale numeric predictors for regularized linear models; tree models generally do not require feature scaling."
        )

    if target_type == "classification":
        if class_count == 2:
            encoding.append(
                "For binary classification, report ROC-AUC and especially PR-AUC when the positive class is rare; select thresholds on validation data."
            )
        else:
            encoding.append(
                "For multiclass classification, include macro-F1 and balanced accuracy alongside accuracy."
            )
    else:
        encoding.append(
            "For regression, report MAE/RMSE and R²; inspect residuals and errors by important segments."
        )

    encoding.append(
        "Keep imputation, encoding, scaling, and feature selection inside a Pipeline fitted separately within each training fold."
    )
    if is_small:
        primary = "Start with a regularized linear baseline; compare a conservative tree ensemble on the same validation folds."
    elif high_cardinality_cols:
        primary = "Benchmark a regularized linear baseline against CatBoost and a tree-boosting alternative with category-aware handling."
    elif high_dimensional:
        primary = "Start with regularized linear models and compare against a tree ensemble after checking dimensionality and leakage."
    else:
        primary = "Benchmark a regularized linear baseline against a gradient-boosted/tree-ensemble baseline."

    caveats = [
        "Association and MI scores are univariate; they can miss features useful only through interactions.",
        "MI is reported in nats and has no universal 'high' threshold for regression; use ranks and domain context rather than fixed cutoffs.",
        "Cramér's V and eta are descriptive effect-size measures, not proof of causality or predictive value.",
        "Model performance depends on the split strategy, target definition, leakage controls, cost of errors, latency, interpretability, and deployment constraints.",
        "Tabular neural networks should be considered only after strong tree-based baselines and a carefully controlled experiment; row count alone is not a sufficient selection rule.",
    ]
    return Recommendation(
        task_type=target_type,
        primary_strategy=primary,
        candidate_models=candidates,
        encoding_guidance=encoding,
        rationale=rationale,
        caveats=caveats,
    )


def build_model_recommendation(
    diagnostic: DiagnosticReport,
    benchmark: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a model shortlist from diagnostics and optional existing CV results.

    This function is deliberately side-effect free: it does not fit estimators,
    split data, tune hyperparameters, or run cross-validation.
    """
    base = diagnostic.recommendation.to_dict()
    summary = diagnostic.summary
    feature_report = diagnostic.feature_report.copy()
    pair_report = diagnostic.pair_report.copy()

    top_features, metric_evidence = _feature_evidence(feature_report)

    flagged_pairs: list[dict[str, Any]] = []
    if not pair_report.empty:
        flagged = require_frame(
            pair_report[column_series(pair_report, "Flagged at threshold")]
        ).head(15)
        flagged_pairs = [
            {
                "feature_1": row["Feature 1"],
                "feature_2": row["Feature 2"],
                "relationship": row["Relationship"],
                "metric": row["Metric"],
                "association": float(row["Association"]),
            }
            for row in _report_rows(flagged)
        ]

    best_cv_model, cv_warning, benchmark_view, cv_based_guidance = _benchmark_evidence(benchmark)

    high_missing: list[str] = [
        row["Feature"]
        for row in _report_rows(diagnostic.column_report)
        if row.get("Missing Rate", 0) >= 0.30
    ]
    shape_candidates = _shape_candidates(summary, metric_evidence)

    candidate_models = list(base.get("candidate_models", []))
    if shape_candidates:
        candidate_models.insert(
            2, "Spline / GAM-augmented regression baseline (candidate to validate)"
        )
    rationale = list(base.get("rationale", []))
    _extend_rationale(
        rationale,
        metric_evidence,
        shape_candidates,
        high_missing,
        summary,
        benchmark,
        best_cv_model,
    )

    return {
        "task_type": base.get("task_type"),
        "primary_strategy": base.get("primary_strategy"),
        "candidate_models": candidate_models,
        "encoding_guidance": base.get("encoding_guidance", []),
        "rationale": rationale,
        "caveats": base.get("caveats", []),
        "confidence": "Exploratory — not a model winner",
        "analysis_mode": "Diagnostics only; no training or CV is run by this recommendation step.",
        "top_features_by_mutual_information": top_features,
        "metric_evidence": metric_evidence,
        "redundant_feature_pairs": flagged_pairs,
        "high_missing_features": high_missing,
        "benchmark_available": benchmark is not None,
        "existing_cv_leader": best_cv_model,
        "benchmark": benchmark_view,
        "cv_interpretation": cv_warning,
        "cv_based_guidance": cv_based_guidance,
        "next_steps": [
            "Confirm each feature is available at the prediction timestamp and remove target leakage.",
            "Define the deployment split: random, grouped, or chronological; do not default to random CV when it violates the data-generating process.",
            "Benchmark a dummy baseline, a regularized linear model, and a tree-based model using identical leakage-safe folds.",
            "Select metrics that match the business cost of errors; for imbalanced classification include average precision and threshold analysis.",
            "Reserve an untouched test set for the final performance estimate after model and feature selection.",
        ],
    }


def _base_rationale(
    high_dimensional: bool,
    is_small: bool,
    high_cardinality_cols: list[str],
    imbalance_ratio: float | None,
) -> list[str]:
    """Explain dataset-size, cardinality and imbalance signals."""
    rationale = [
        "This is an exploratory shortlist, not a fitted-model winner. Feature-wise associations cannot establish out-of-sample predictive performance.",
        "Compare a regularized linear baseline with a tree ensemble on identical, leakage-safe folds before choosing a family.",
    ]
    if high_dimensional:
        rationale.append(
            "The feature count is at least as large as the row count; prioritize regularization and check feature selection inside cross-validation."
        )
    if is_small:
        rationale.append(
            "The dataset has fewer than 1,000 labeled rows; prefer simple baselines, conservative model capacity, and uncertainty-aware validation."
        )
    if high_cardinality_cols:
        rationale.append(
            "High-cardinality categorical columns were found: "
            + ", ".join(high_cardinality_cols[:8])
            + (" …" if len(high_cardinality_cols) > 8 else "")
            + ". Benchmark category-aware methods and measure rare-category behavior."
        )
    if imbalance_ratio is not None and imbalance_ratio >= 10:
        rationale.append(
            f"The largest class is about {imbalance_ratio:.1f}\u00d7 the smallest; include class-sensitive metrics and threshold analysis."
        )
    return rationale


def _report_rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Expose internal report records with validated string column names."""
    column_names(frame)
    # pandas guarantees record-oriented dictionaries keyed by frame columns.
    return cast(list[dict[str, Any]], frame.to_dict(orient="records"))


def _optional_number(value: object) -> float | None:
    """Read numeric association evidence, keeping undefined values absent."""
    if value is None or value is pd.NA:
        return None
    if not isinstance(value, SupportsFloat | SupportsIndex):
        raise TypeError("Expected numeric association evidence.")
    number = float(value)
    return None if isnan(number) else number


def _feature_evidence(
    feature_report: pd.DataFrame,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect the leading MI and type-specific association evidence."""
    top_features: list[dict[str, Any]] = []
    metric_evidence: list[dict[str, Any]] = []
    if not feature_report.empty:
        ranked = feature_report.sort_values(
            "Mutual Information (nats)", ascending=False, na_position="last"
        ).head(8)
        for row in _report_rows(ranked):
            mi = row.get("Mutual Information (nats)")
            item = {
                "feature": row.get("Feature"),
                "type": row.get("Type"),
                "mutual_information_nats": _optional_number(mi),
                "mi_rank": _optional_number(row.get("MI Rank")),
                "missing_rate": _optional_number(row.get("Missing Rate")),
            }
            top_features.append(item)
            relevant_metrics: dict[str, float] = {}
            for metric_name in (
                "Pearson r",
                "Spearman rho",
                "Eta",
                "Bias-corrected Cramer's V",
                "Theil's U (target | feature)",
            ):
                value = _optional_number(row.get(metric_name))
                if value is not None:
                    relevant_metrics[metric_name] = value
            metric_evidence.append({**item, "type_specific_metrics": relevant_metrics})
    return top_features, metric_evidence


def _benchmark_evidence(
    benchmark: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, str, dict[str, Any] | None, str]:
    """Summarize an existing benchmark without executing training."""
    if benchmark is None:
        return (
            None,
            "No matching cross-validation results are attached. No predictive models were trained for this recommendation.",
            None,
            "No prior CV metrics are attached; this is an EDA-based shortlist, not an empirical ranking.",
        )

    summary = benchmark.get("summary", {})
    score_rows = benchmark.get("scores", [])
    benchmark_view = {"summary": summary, "scores": score_rows}
    metric = summary.get("primary_metric")
    if score_rows and isinstance(metric, str) and metric:
        leader_row = score_rows[0]
        model = leader_row.get("Model")
        score = _cv_score(leader_row.get(metric))
        if isinstance(model, str) and model and score is not None:
            best_cv_model = {
                "model": model,
                "metric": metric,
                "value": score,
                "train_cv_gaps": {
                    key.removeprefix("Train-CV Gap "): _cv_score(value)
                    for key, value in leader_row.items()
                    if key.startswith("Train-CV Gap ")
                },
            }
            cv_warning = summary.get(
                "selection_warning",
                "Previously generated baseline CV results are descriptive; confirm finalists on untouched validation data.",
            )
            cv_based_guidance = (
                f"Among the previously evaluated fixed baselines, {model} "
                f"currently leads on {metric} ({score}). "
                "Review training-to-CV gaps, fold variability and an untouched test set before selecting it."
            )
            return best_cv_model, cv_warning, benchmark_view, cv_based_guidance
    return (
        None,
        "The attached cross-validation results contain no usable leading score.",
        benchmark_view,
        "Use the feature evidence to shortlist candidates. The attached results provide no empirical ranking.",
    )


def _cv_score(value: object) -> int | float | None:
    """Return a usable JSON score while keeping zero distinct from missing evidence."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and isfinite(value):
        return value
    return None


def _shape_candidates(summary: dict[str, Any], metric_evidence: list[dict[str, Any]]) -> list[str]:
    """Identify regression signals worth investigating for monotone structure."""
    shape_candidates: list[str] = []
    if summary.get("target_type") == "regression":
        for item in metric_evidence:
            metrics = item["type_specific_metrics"]
            pearson = metrics.get("Pearson r")
            spearman = metrics.get("Spearman rho")
            if pearson is not None and spearman is not None and abs(spearman) > abs(pearson):
                shape_candidates.append(item["feature"])
    return shape_candidates


def _extend_rationale(
    rationale: list[str],
    metric_evidence: list[dict[str, Any]],
    shape_candidates: list[str],
    high_missing: list[str],
    summary: dict[str, Any],
    benchmark: dict[str, Any] | None,
    best_cv_model: dict[str, Any] | None,
) -> None:
    """Append evidence-specific interpretation without changing model rankings."""
    if metric_evidence:
        leading = metric_evidence[:3]
        signal_text = "; ".join(
            f"{item['feature']} (MI={item['mutual_information_nats']:.3g} nats)"
            if item["mutual_information_nats"] is not None
            else str(item["feature"])
            for item in leading
        )
        rationale.append(
            "The strongest marginal feature\u2013target dependence estimates are: "
            + signal_text
            + ". Use these as investigation priorities, not as proof of causal or out-of-sample value."
        )
        if summary.get("target_type") == "regression" and shape_candidates:
            rationale.append(
                "Spearman magnitude exceeds Pearson magnitude for: "
                + ", ".join(shape_candidates[:5])
                + ". Inspect scatterplots and residual patterns; this can indicate monotonic structure not summarized by a linear correlation."
            )
    if high_missing:
        rationale.append(
            "Missingness is at least 30% in: "
            + ", ".join(high_missing[:8])
            + ". Investigate its mechanism and fit imputers within each training fold."
        )
    if benchmark is not None and best_cv_model is not None:
        gaps = best_cv_model.get("train_cv_gaps", {})
        available_gaps = {name: value for name, value in gaps.items() if value is not None}
        if available_gaps:
            rationale.append(
                "The leading prior CV baseline includes fold-training versus held-out-fold gaps: "
                + ", ".join(f"{name}={value:.3g}" for name, value in available_gaps.items())
                + ". Inspect these gaps alongside fold variance and learning curves; no universal cutoff is applied."
            )
    if summary.get("pairwise_truncated"):
        rationale.append(
            "Pairwise diagnostics were limited to the reported feature subset; the scan is not exhaustive."
        )
