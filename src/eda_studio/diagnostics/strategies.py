"""Diagnostics strategies for EDA Studio."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import Any, cast

import numpy as np
import pandas as pd

from eda_studio.contracts import DiagnosticEvidence, TargetType, UndefinedStatistic
from eda_studio.data.schema import (
    column_series,
    is_numeric_feature,
    numeric_series,
    prepare_analysis_frame,
    string_values,
    validate_inputs,
)
from eda_studio.diagnostics.associations import (
    correlation_ratio,
    cramers_v_bias_corrected,
    mutual_information_scores,
    safe_corr,
    theils_u,
)
from eda_studio.diagnostics.profiling import column_profile


def diagnose(
    df: pd.DataFrame,
    features: Sequence[str],
    target: str,
    target_type: TargetType,
    *,
    categorical_features: Sequence[str] | None = None,
    redundancy_threshold: float = 0.85,
    high_cardinality_threshold: int = 30,
    n_neighbors: int = 3,
    random_state: int = 42,
    max_pairwise_features: int = 100,
) -> DiagnosticEvidence:
    """Diagnose a mixed-type tabular dataset and return an explainable shortlist.

    Parameters
    ----------
    df:
        Input pandas DataFrame.
    features:
        Predictor column names. The target must not be included.
    target:
        Target column name.
    target_type:
        Either ``"classification"`` or ``"regression"``.
    categorical_features:
        Optional override for numeric-coded categorical/ordinal identifiers.
        Other columns are inferred from their pandas dtypes.
    redundancy_threshold:
        Descriptive association threshold used to flag feature pairs. This is
        a configurable heuristic, not a universal feature-removal rule.
    high_cardinality_threshold:
        Unique-value count at or above which a categorical column is flagged.
    n_neighbors:
        Neighbors used by scikit-learn's continuous MI estimator.
    random_state:
        Reproducibility seed for MI estimation.
    max_pairwise_features:
        Maximum number of features included in O(p²) pair diagnostics. When
        exceeded, the top-MI features are used and the report records this.

    Returns:
        Diagnostic evidence including feature-target, pair and quality reports.
    """
    features, forced_cats = validate_inputs(df, features, target, target_type, categorical_features)
    if not 0 <= redundancy_threshold <= 1:
        raise ValueError("redundancy_threshold must be between 0 and 1.")
    if high_cardinality_threshold < 2:
        raise ValueError("high_cardinality_threshold must be >= 2.")
    if max_pairwise_features < 2:
        raise ValueError("max_pairwise_features must be >= 2.")
    if n_neighbors < 1:
        raise ValueError("n_neighbors must be >= 1.")

    X, y, _ = prepare_analysis_frame(df, features, target, target_type)
    numeric_cols = [
        col
        for col in features
        if col not in forced_cats and is_numeric_feature(column_series(X, col))
    ]
    categorical_cols = [col for col in features if col not in numeric_cols]

    mi_map = mutual_information_scores(
        X, y, numeric_cols, categorical_cols, target_type, n_neighbors, random_state
    )

    feature_report, target_rows = _feature_associations(
        X, y, features, numeric_cols, categorical_cols, target_type, mi_map
    )

    pair_features, pairwise_truncated = _pair_scope(features, feature_report, max_pairwise_features)

    pair_report = _pair_associations(X, pair_features, numeric_cols, redundancy_threshold)

    column_report = column_profile(X, features, numeric_cols)

    high_card_cols = [
        col
        for col in categorical_cols
        if column_series(X, col).nunique(dropna=True) >= high_cardinality_threshold
    ]
    class_count: int | None = None
    imbalance_ratio: float | None = None
    if target_type == "classification":
        counts = y.value_counts(dropna=True)
        class_count = int(counts.size)
        imbalance_ratio = float(counts.max() / counts.min()) if counts.min() > 0 else None

    notes = _diagnostic_notes(X, features, pairwise_truncated, target_type, imbalance_ratio)

    summary: dict[str, Any] = {
        "target": target,
        "target_type": target_type,
        "n_rows_used": len(X),
        "n_rows_dropped_for_target": int(len(df) - len(X)),
        "n_features": len(features),
        "n_numeric_features": len(numeric_cols),
        "n_categorical_features": len(categorical_cols),
        "categorical_share": float(len(categorical_cols) / len(features)),
        "high_cardinality_threshold": int(high_cardinality_threshold),
        "high_cardinality_features": high_card_cols,
        "class_count": class_count,
        "class_imbalance_ratio": imbalance_ratio,
        "redundancy_threshold": float(redundancy_threshold),
        "n_pairs_evaluated": len(pair_report),
        "pairwise_truncated": pairwise_truncated,
        "pairwise_features_evaluated": pair_features,
        "n_pairs_flagged": int(column_series(pair_report, "Flagged at threshold").sum())
        if not pair_report.empty
        else 0,
        "notes": notes,
    }
    summary["findings"] = [
        *_diagnostic_findings(X, target_rows, pair_features, pairwise_truncated),
        *_undefined_associations(X, y, numeric_cols, target_type, target_rows, pair_report),
        *_undefined_profile(column_report, len(X)),
    ]

    return DiagnosticEvidence(feature_report, pair_report, column_report, summary)


def _feature_associations(
    X: pd.DataFrame,
    y: pd.Series[Any],
    features: Sequence[str],
    numeric_cols: list[str],
    categorical_cols: list[str],
    target_type: TargetType,
    mi_map: dict[str, float],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Compute feature-target statistics and MI ranks."""
    target_rows: list[dict[str, Any]] = []
    for col in features:
        row: dict[str, Any] = {
            "Feature": col,
            "Type": "Numeric" if col in numeric_cols else "Categorical",
            "Missing Rate": float(column_series(X, col).isna().mean()),
            "Cardinality": int(column_series(X, col).nunique(dropna=True)),
            "Pearson r": np.nan,
            "Spearman rho": np.nan,
            "Eta": np.nan,
            "Bias-corrected Cramer's V": np.nan,
            "Theil's U (target | feature)": np.nan,
            "Mutual Information (nats)": mi_map.get(col, np.nan),
        }
        if col in numeric_cols and target_type == "regression":
            row["Pearson r"] = safe_corr(column_series(X, col), y, "pearson")
            row["Spearman rho"] = safe_corr(column_series(X, col), y, "spearman")
        elif col in numeric_cols and target_type == "classification":
            row["Eta"] = correlation_ratio(y.astype(object), column_series(X, col))
        elif col in categorical_cols and target_type == "regression":
            row["Eta"] = correlation_ratio(column_series(X, col).astype("object"), y)
        else:
            row["Bias-corrected Cramer's V"] = cramers_v_bias_corrected(
                column_series(X, col).astype("object"), y.astype("object")
            )
            row["Theil's U (target | feature)"] = theils_u(
                column_series(X, col).astype("object"), y.astype("object")
            )
        target_rows.append(row)

    feature_report = pd.DataFrame(target_rows)
    feature_report["MI Rank"] = column_series(feature_report, "Mutual Information (nats)").rank(
        method="min", ascending=False
    )
    feature_report["MI Percentile"] = column_series(
        feature_report, "Mutual Information (nats)"
    ).rank(pct=True, ascending=True)
    feature_report = feature_report.sort_values(
        ["Mutual Information (nats)", "Feature"],
        ascending=[False, True],
        na_position="last",
    ).reset_index(drop=True)
    return feature_report, target_rows


def _pair_scope(
    features: Sequence[str], feature_report: pd.DataFrame, max_pairwise_features: int
) -> tuple[list[str], bool]:
    """Choose and disclose the bounded MI-ranked pair scan scope."""
    # Limit quadratic work on wide data. The selected set is explicitly exposed
    # in summary so this cannot be mistaken for an exhaustive all-pairs scan.
    pair_features = list(features)
    pairwise_truncated = False
    if len(pair_features) > max_pairwise_features:
        pairwise_truncated = True
        top = string_values(
            column_series(feature_report.dropna(subset=["Mutual Information (nats)"]), "Feature")
        )
        pair_features = top[:max_pairwise_features]
        if len(pair_features) < max_pairwise_features:
            remaining = [c for c in features if c not in pair_features]
            pair_features.extend(remaining[: max_pairwise_features - len(pair_features)])
        # Truncation is exposed in structured summary metadata.
    return pair_features, pairwise_truncated


def _pair_associations(
    X: pd.DataFrame, pair_features: list[str], numeric_cols: list[str], redundancy_threshold: float
) -> pd.DataFrame:
    """Compute pairwise associations for the selected feature scope."""
    pair_rows: list[dict[str, Any]] = []
    for c1, c2 in combinations(pair_features, 2):
        is_num1, is_num2 = c1 in numeric_cols, c2 in numeric_cols
        pearson_abs = np.nan
        spearman_abs = np.nan
        eta_score = np.nan
        cramers_v_score = np.nan
        u_2_given_1 = np.nan
        u_1_given_2 = np.nan
        if is_num1 and is_num2:
            pearson_abs = abs(safe_corr(column_series(X, c1), column_series(X, c2), "pearson"))
            spearman_abs = abs(safe_corr(column_series(X, c1), column_series(X, c2), "spearman"))
            vals = {"Pearson |r|": pearson_abs, "Spearman |rho|": spearman_abs}
            metric = max(vals, key=lambda key: vals[key] if pd.notna(vals[key]) else -1)
            score = vals[metric]
            relation = "Numeric\u2013numeric"
        elif not is_num1 and not is_num2:
            metric = "Bias-corrected Cramer's V"
            score = cramers_v_bias_corrected(
                column_series(X, c1).astype("object"), column_series(X, c2).astype("object")
            )
            cramers_v_score = score
            u_2_given_1 = theils_u(
                column_series(X, c1).astype("object"), column_series(X, c2).astype("object")
            )
            u_1_given_2 = theils_u(
                column_series(X, c2).astype("object"), column_series(X, c1).astype("object")
            )
            relation = "Categorical\u2013categorical"
        else:
            cat_col, num_col = (c1, c2) if not is_num1 else (c2, c1)
            metric = "Eta"
            score = correlation_ratio(
                column_series(X, cat_col).astype("object"), column_series(X, num_col)
            )
            eta_score = score
            relation = "Categorical\u2013numeric"

        pair_rows.append(
            {
                "Feature 1": c1,
                "Feature 2": c2,
                "Relationship": relation,
                "Metric": metric,
                "Association": score,
                "Pearson |r|": pearson_abs,
                "Spearman |rho|": spearman_abs,
                "Eta": eta_score,
                "Bias-corrected Cramer's V": cramers_v_score,
                "Theil U (Feature 2 | Feature 1)": u_2_given_1,
                "Theil U (Feature 1 | Feature 2)": u_1_given_2,
                "Flagged at threshold": bool(pd.notna(score) and score >= redundancy_threshold),
            }
        )
    pair_report = pd.DataFrame(
        pair_rows,
        columns=pd.Index(
            [
                "Feature 1",
                "Feature 2",
                "Relationship",
                "Metric",
                "Association",
                "Pearson |r|",
                "Spearman |rho|",
                "Eta",
                "Bias-corrected Cramer's V",
                "Theil U (Feature 2 | Feature 1)",
                "Theil U (Feature 1 | Feature 2)",
                "Flagged at threshold",
            ]
        ),
    )
    if not pair_report.empty:
        pair_report = pair_report.sort_values(
            "Association", ascending=False, na_position="last"
        ).reset_index(drop=True)
    return pair_report


def _diagnostic_notes(
    X: pd.DataFrame,
    features: Sequence[str],
    pairwise_truncated: bool,
    target_type: TargetType,
    imbalance_ratio: float | None,
) -> list[str]:
    """Explain data conditions without emitting software warnings."""
    notes: list[str] = []
    if len(X) < 200:
        notes.append("Small sample: association estimates and MI rankings may be unstable.")
    if any(pd.api.types.is_datetime64_any_dtype(column_series(X, c)) for c in features):
        notes.append(
            "Datetime columns are inferred as categorical; engineer time features before modelling."
        )
    if any(column_series(X, c).nunique(dropna=True) == 0 for c in features):
        notes.append("One or more predictors are entirely missing.")
    if pairwise_truncated:
        notes.append(
            "Pairwise report is truncated to the MI-ranked feature subset; it is not exhaustive."
        )
    if target_type == "classification" and imbalance_ratio is not None and imbalance_ratio >= 10:
        notes.append(
            "Class imbalance is substantial; accuracy alone is not an adequate evaluation metric."
        )
    return notes


def _diagnostic_findings(
    X: pd.DataFrame,
    target_rows: list[dict[str, Any]],
    pair_features: list[str],
    pairwise_truncated: bool,
) -> list[dict[str, Any]]:
    """Describe truncated and undefined calculations as structured findings."""
    findings: list[dict[str, Any]] = [
        {
            "code": "pairwise_truncated",
            "scope": "feature_pairs",
            "severity": "info",
            "support": len(pair_features),
            "reason": "Configured pairwise feature limit",
        }
        for _ in [0]
        if pairwise_truncated
    ]
    for row in target_rows:
        if pd.isna(row["Mutual Information (nats)"]):
            findings.append(
                {
                    "code": "undefined_mi",
                    "scope": row["Feature"],
                    "severity": "info",
                    "support": int(column_series(X, row["Feature"]).notna().sum()),
                    "reason": "Insufficient usable feature variation or support",
                }
            )
    return findings


def _undefined_associations(
    X: pd.DataFrame,
    y: pd.Series[Any],
    numeric: list[str],
    target_type: TargetType,
    target_rows: list[dict[str, Any]],
    pair_report: pd.DataFrame,
) -> list[UndefinedStatistic]:
    """Explain applicable null association values using the statistic's paired support."""
    findings: list[UndefinedStatistic] = []
    for row in target_rows:
        feature = cast(str, row["Feature"])
        values = column_series(X, feature)
        if pd.isna(row["Mutual Information (nats)"]):
            support = int(values.count())
            findings.append(
                {
                    "code": "no_observed_feature_values" if support == 0 else "constant_feature",
                    "scope": feature,
                    "severity": "info",
                    "metric": "Mutual Information (nats)",
                    "support": support,
                }
            )
        findings.extend(
            _association_reasons(
                row,
                feature,
                values,
                y,
                feature in numeric,
                target_type == "regression",
            )
        )
    for pair in pair_report.to_dict(orient="records"):
        left = cast(str, pair["Feature 1"])
        right = cast(str, pair["Feature 2"])
        findings.extend(
            _association_reasons(
                cast(dict[str, Any], pair),
                (left, right),
                column_series(X, left),
                column_series(X, right),
                left in numeric,
                right in numeric,
            )
        )
    return findings


def _association_reasons(
    row: Mapping[str, Any],
    scope: str | tuple[str, str],
    left: pd.Series[Any],
    right: pd.Series[Any],
    left_numeric: bool,
    right_numeric: bool,
) -> list[UndefinedStatistic]:
    """Use the same finite or complete pairs and response direction as the metric."""
    pair = isinstance(scope, tuple)
    if left_numeric and right_numeric:
        metrics = ("Pearson |r|", "Spearman |rho|") if pair else ("Pearson r", "Spearman rho")
    elif left_numeric or right_numeric:
        metrics = ("Eta",)
    else:
        direction = ("Theil U (Feature 2 | Feature 1)", "Theil U (Feature 1 | Feature 2)")
        metrics = ("Bias-corrected Cramer's V",) + (
            direction if pair else ("Theil's U (target | feature)",)
        )
    unavailable = [metric for metric in metrics if pd.isna(row[metric])]
    if not unavailable:
        return []

    if left_numeric:
        left = numeric_series(left).replace([np.inf, -np.inf], np.nan)
    if right_numeric:
        right = numeric_series(right).replace([np.inf, -np.inf], np.nan)
    valid = left.notna() & right.notna()
    support = int(valid.sum())
    left_levels = int(left.loc[valid].nunique())
    right_levels = int(right.loc[valid].nunique())
    findings: list[UndefinedStatistic] = []
    for metric in unavailable:
        findings.append(
            {
                "code": _association_reason(metric, support, left_levels, right_levels),
                "scope": scope,
                "severity": "info",
                "metric": metric,
                "support": support,
            }
        )
    return findings


def _association_reason(metric: str, support: int, left_levels: int, right_levels: int) -> str:
    """Distinguish insufficient pairs from degenerate denominators and numerical results."""
    correlation = metric.startswith(("Pearson", "Spearman"))
    if support < (3 if correlation else 2):
        return "insufficient_paired_support"
    if correlation:
        return "constant_input" if min(left_levels, right_levels) < 2 else "nonfinite_association"
    if metric == "Eta":
        return "constant_numeric_response"
    if metric == "Bias-corrected Cramer's V":
        return (
            "insufficient_observed_levels"
            if min(left_levels, right_levels) < 2
            else "degenerate_corrected_table"
        )
    return "zero_response_entropy"


def _undefined_profile(profile: pd.DataFrame, rows_used: int) -> list[UndefinedStatistic]:
    """Explain unavailable feature summaries on the analytical view."""
    findings: list[UndefinedStatistic] = []
    for row in profile.to_dict(orient="records"):
        support = rows_used - int(row["Missing Count"])
        numeric = row["Type"] == "Numeric"
        if support == 0:
            metrics = (
                ("Mean", "Std", "Min", "P25", "Median", "P75", "Max")
                if numeric
                else ("Most Frequent",)
            )
            code = "no_observed_feature_values"
        elif numeric and support == 1:
            metrics = ("Std",)
            code = "insufficient_support"
        elif numeric and pd.isna(row["Std"]):
            metrics = ("Std",)
            code = "outside_float_range"
        else:
            continue
        findings.extend(
            {
                "code": code,
                "scope": str(row["Feature"]),
                "severity": "info",
                "metric": metric,
                "support": support,
            }
            for metric in metrics
        )
    return findings
