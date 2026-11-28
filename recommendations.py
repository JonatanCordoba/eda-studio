"""Explainable recommendation layer that never trains a model."""

from __future__ import annotations

from typing import Any

import pandas as pd

from eda_studio import DiagnosticReport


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

    top_features = []
    metric_evidence = []
    if not feature_report.empty:
        ranked = feature_report.sort_values("Mutual Information (nats)", ascending=False, na_position="last").head(8)
        for row in ranked.to_dict(orient="records"):
            mi = row.get("Mutual Information (nats)")
            item = {
                "feature": row.get("Feature"),
                "type": row.get("Type"),
                "mutual_information_nats": float(mi) if pd.notna(mi) else None,
                "mi_rank": float(row.get("MI Rank")) if pd.notna(row.get("MI Rank")) else None,
                "missing_rate": float(row.get("Missing Rate")) if pd.notna(row.get("Missing Rate")) else None,
            }
            top_features.append(item)
            relevant_metrics = {}
            for metric_name in (
                "Pearson r", "Spearman rho", "Eta", "Bias-corrected Cramer's V",
                "Theil's U (target | feature)",
            ):
                value = row.get(metric_name)
                if pd.notna(value):
                    relevant_metrics[metric_name] = float(value)
            metric_evidence.append({**item, "type_specific_metrics": relevant_metrics})

    flagged_pairs = []
    if not pair_report.empty:
        flagged = pair_report[pair_report["Flagged at threshold"]].head(15)
        flagged_pairs = [
            {
                "feature_1": row["Feature 1"], "feature_2": row["Feature 2"],
                "relationship": row["Relationship"], "metric": row["Metric"],
                "association": float(row["Association"]),
            }
            for row in flagged.to_dict(orient="records")
        ]

    best_cv_model = None
    cv_warning = "No matching cross-validation results are attached. No predictive models were trained for this recommendation."
    benchmark_view = None
    cv_based_guidance = "No prior CV metrics are attached; this is an EDA-based shortlist, not an empirical ranking."
    if benchmark is not None:
        score_rows = benchmark.get("scores", [])
        metric = benchmark.get("summary", {}).get("primary_metric")
        if score_rows and metric:
            leader_row = score_rows[0]
            gap_fields = {
                key.replace("Train-CV Gap ", ""): value
                for key, value in leader_row.items()
                if key.startswith("Train-CV Gap ")
            }
            best_cv_model = {
                "model": leader_row.get("Model"),
                "metric": metric,
                "value": leader_row.get(metric),
                "train_cv_gaps": gap_fields,
            }
            cv_warning = benchmark.get("summary", {}).get(
                "selection_warning",
                "Previously generated baseline CV results are descriptive; confirm finalists on untouched validation data.",
            )
            cv_based_guidance = (
                f"Among the previously evaluated fixed baselines, {best_cv_model['model']} "
                f"currently leads on {best_cv_model['metric']} ({best_cv_model['value']}). "
                "Review training-to-CV gaps, fold variability and an untouched test set before selecting it."
            )
        benchmark_view = {
            "summary": benchmark.get("summary", {}),
            "scores": score_rows,
        }

    high_missing = [
        row["Feature"] for row in diagnostic.column_report.to_dict(orient="records")
        if row.get("Missing Rate", 0) >= 0.30
    ]
    shape_candidates = []
    if summary.get("target_type") == "regression":
        for item in metric_evidence:
            metrics = item["type_specific_metrics"]
            pearson = metrics.get("Pearson r")
            spearman = metrics.get("Spearman rho")
            if pearson is not None and spearman is not None and abs(spearman) > abs(pearson):
                shape_candidates.append(item["feature"])
    candidate_models = list(base.get("candidate_models", []))
    if shape_candidates:
        candidate_models.insert(2, "Spline / GAM-augmented regression baseline (candidate to validate)")
    rationale = list(base.get("rationale", []))
    if metric_evidence:
        leading = metric_evidence[:3]
        signal_text = "; ".join(
            f"{item['feature']} (MI={item['mutual_information_nats']:.3g} nats)"
            if item["mutual_information_nats"] is not None else str(item["feature"])
            for item in leading
        )
        rationale.append(
            "The strongest marginal feature–target dependence estimates are: "
            + signal_text
            + ". Use these as investigation priorities, not as proof of causal or out-of-sample value."
        )
        if summary.get("target_type") == "regression":
            if shape_candidates:
                rationale.append(
                    "Spearman magnitude exceeds Pearson magnitude for: "
                    + ", ".join(shape_candidates[:5])
                    + ". Inspect scatterplots and residual patterns; this can indicate monotonic structure not summarized by a linear correlation."
                )
    if high_missing:
        rationale.append(
            "Missingness is at least 30% in: " + ", ".join(high_missing[:8])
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
        rationale.append("Pairwise diagnostics were limited to the reported feature subset; the scan is not exhaustive.")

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
