"""Exploratory diagnostics and evidence-based tabular model recommendations.

The module deliberately separates:
    1. descriptive feature/target and feature/feature diagnostics, and
    2. empirical baseline model comparison with cross-validation.

Diagnostics are not a substitute for validation. In particular, do not use
full-dataset target diagnostics to select features and then report CV scores on
the same observations as if the selection had happened inside each fold.
"""

from __future__ import annotations

__version__ = "0.1.0"

from dataclasses import asdict, dataclass
from itertools import combinations
import warnings
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, pearsonr, spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingClassifier,
    HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

TargetType = Literal["classification", "regression"]


@dataclass
class Recommendation:
    """A cautious, explainable shortlist rather than a guaranteed best model."""

    task_type: str
    primary_strategy: str
    candidate_models: list[str]
    encoding_guidance: list[str]
    rationale: list[str]
    caveats: list[str]
    confidence: str = "Exploratory — validate empirically"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DiagnosticReport:
    """Structured results returned by :func:`diagnose_and_recommend`."""

    feature_report: pd.DataFrame
    pair_report: pd.DataFrame
    column_report: pd.DataFrame
    summary: dict[str, Any]
    recommendation: Recommendation


@dataclass
class BenchmarkReport:
    """Cross-validated baseline scores and benchmark metadata."""

    scores: pd.DataFrame
    summary: dict[str, Any]


def _validate_inputs(
    df: pd.DataFrame,
    features: Sequence[str],
    target: str,
    target_type: TargetType,
    categorical_features: Sequence[str] | None = None,
) -> tuple[list[str], list[str]]:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if not df.columns.is_unique:
        raise ValueError("df must have unique column names.")
    if isinstance(features, (str, bytes)):
        raise TypeError("features must be a sequence of column names, not a single string.")
    if categorical_features is not None and isinstance(categorical_features, (str, bytes)):
        raise TypeError("categorical_features must be a sequence of column names, not a single string.")
    if target_type not in ("classification", "regression"):
        raise ValueError("target_type must be 'classification' or 'regression'.")
    if not isinstance(target, str) or not target:
        raise ValueError("target must be a non-empty column name.")
    if target not in df.columns:
        raise ValueError(f"Target column {target!r} is not present in df.")

    feature_list = list(features)
    if not feature_list:
        raise ValueError("At least one feature must be supplied.")
    if len(feature_list) != len(set(feature_list)):
        raise ValueError("features contains duplicate column names.")
    if target in feature_list:
        raise ValueError("target must not also appear in features.")
    missing = [col for col in feature_list if col not in df.columns]
    if missing:
        raise ValueError(f"Feature columns not found in df: {missing}")

    forced_cats = list(categorical_features or [])
    unknown_cats = [col for col in forced_cats if col not in feature_list]
    if unknown_cats:
        raise ValueError(
            "categorical_features must be a subset of features; invalid: "
            f"{unknown_cats}"
        )
    return feature_list, forced_cats


def _is_numeric_feature(series: pd.Series) -> bool:
    """Infer numeric predictors, treating booleans and datetimes as categorical."""
    return bool(pd.api.types.is_numeric_dtype(series.dtype)) and not bool(
        pd.api.types.is_bool_dtype(series.dtype)
    )


def _prepare_analysis_frame(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    target_type: TargetType,
) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    work = df.loc[:, features + [target]].copy()
    if target_type == "regression":
        y = pd.to_numeric(work[target], errors="coerce")
        y = y.replace([np.inf, -np.inf], np.nan)
        valid = y.notna()
        y = y.loc[valid].astype(float)
    else:
        y = work[target]
        valid = y.notna()
        y = y.loc[valid]
        if y.nunique(dropna=True) < 2:
            raise ValueError("Classification requires at least two target classes.")

    valid_positions = np.flatnonzero(valid.to_numpy())
    X = work.loc[valid, features].copy()
    # Treat positive/negative infinity as missing rather than allowing metrics
    # or encoders to fail with opaque numerical errors.
    for col in features:
        if _is_numeric_feature(X[col]):
            X[col] = pd.to_numeric(X[col], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
    if len(X) < 4:
        raise ValueError(
            "At least 4 rows with a valid target are required for diagnostics; "
            f"received {len(X)}."
        )
    return X, y, valid_positions


def cramers_v_bias_corrected(x: pd.Series, y: pd.Series) -> float:
    """Bias-corrected Cramér's V for two nominal variables.

    Uses the finite-sample correction described by Bergsma (2013). Returns NaN
    when there are fewer than two observed levels in either variable.
    """
    valid = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(valid) < 2:
        return float("nan")
    x_codes, _ = pd.factorize(valid["x"].astype(object), sort=False)
    y_codes, _ = pd.factorize(valid["y"].astype(object), sort=False)
    table = pd.crosstab(x_codes, y_codes)
    if min(table.shape) < 2:
        return 0.0
    n = float(table.to_numpy().sum())
    if n <= 1:
        return float("nan")
    try:
        chi2 = float(chi2_contingency(table.to_numpy(), correction=False).statistic)
    except ValueError:
        return float("nan")

    r, k = table.shape
    phi2 = chi2 / n
    phi2_corrected = max(
        0.0, phi2 - ((k - 1) * (r - 1)) / (n - 1)
    )
    r_corrected = r - ((r - 1) ** 2) / (n - 1)
    k_corrected = k - ((k - 1) ** 2) / (n - 1)
    denominator = min(k_corrected - 1, r_corrected - 1)
    if denominator <= 0:
        return 0.0
    return float(np.clip(np.sqrt(phi2_corrected / denominator), 0.0, 1.0))


def theils_u(x: pd.Series, y: pd.Series) -> float:
    """Theil's U, the uncertainty in categorical ``y`` reduced by knowing ``x``.

    This is directional: ``theils_u(x, y)`` estimates U(Y | X), whereas
    ``theils_u(y, x)`` estimates U(X | Y). It is the mutual information divided
    by the entropy of the target-side variable. It can be optimistic for
    high-cardinality predictors on small samples, so treat it descriptively.
    """
    valid = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(valid) < 2 or valid["y"].nunique() < 2:
        return 0.0
    x_codes, _ = pd.factorize(valid["x"].astype(object), sort=False)
    y_codes, _ = pd.factorize(valid["y"].astype(object), sort=False)
    table = pd.crosstab(x_codes, y_codes).to_numpy(dtype=float)
    total = float(table.sum())
    if total <= 0:
        return 0.0
    joint = table / total
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    expected = px @ py
    mask = joint > 0
    mutual_information = float(np.sum(joint[mask] * np.log(joint[mask] / expected[mask])))
    p_y = py.ravel()
    entropy_y = float(-np.sum(p_y[p_y > 0] * np.log(p_y[p_y > 0])))
    if entropy_y <= 0:
        return 0.0
    return float(np.clip(mutual_information / entropy_y, 0.0, 1.0))


def correlation_ratio(categories: pd.Series, values: pd.Series) -> float:
    """Correlation ratio (eta) for categorical groups and numeric values."""
    valid = pd.DataFrame({"category": categories, "value": values}).dropna()
    if len(valid) < 2 or valid["category"].nunique() < 2:
        return 0.0
    vals = pd.to_numeric(valid["value"], errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(vals)
    valid = valid.loc[finite]
    vals = vals[finite]
    if len(vals) < 2 or np.var(vals) == 0:
        return 0.0

    grand_mean = float(np.mean(vals))
    between = 0.0
    group_codes, _ = pd.factorize(valid["category"].astype(object), sort=False)
    grouped_values = pd.DataFrame({"group_code": group_codes, "value": vals})
    for _, group in grouped_values.groupby("group_code", sort=False):
        group_vals = group["value"].to_numpy(dtype=float)
        if len(group_vals):
            between += len(group_vals) * (float(np.mean(group_vals)) - grand_mean) ** 2
    total = float(np.sum((vals - grand_mean) ** 2))
    return float(np.sqrt(np.clip(between / total, 0.0, 1.0))) if total > 0 else 0.0


def _safe_corr(x: pd.Series, y: pd.Series, method: Literal["pearson", "spearman"]) -> float:
    valid = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(valid) < 3:
        return float("nan")
    x_values = pd.to_numeric(valid["x"], errors="coerce").to_numpy(dtype=float)
    y_values = pd.to_numeric(valid["y"], errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(x_values) & np.isfinite(y_values)
    x_values, y_values = x_values[finite], y_values[finite]
    if len(x_values) < 3 or np.unique(x_values).size < 2 or np.unique(y_values).size < 2:
        return 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if method == "pearson":
            result = pearsonr(x_values, y_values).statistic
        else:
            result = spearmanr(x_values, y_values).statistic
    return float(result) if np.isfinite(result) else 0.0


def _categorical_codes(series: pd.Series) -> np.ndarray:
    """Encode nominal values as codes without implying an ordinal distance."""
    values = series.astype(object).copy()
    sentinel = "__MODEL_SELECTION_MISSING__"
    while values.eq(sentinel).any():
        sentinel += "_"
    values = values.where(values.notna(), sentinel)
    codes, _ = pd.factorize(values, sort=False)
    return codes.astype(float)


def _mutual_information_scores(
    X: pd.DataFrame,
    y: pd.Series,
    numeric_cols: list[str],
    categorical_cols: list[str],
    target_type: TargetType,
    n_neighbors: int,
    random_state: int,
) -> dict[str, float]:
    """Estimate univariate MI; categorical codes are explicitly marked discrete."""
    from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
    features = list(X.columns)
    n_rows = len(X)
    if n_rows < 4:
        return {col: float("nan") for col in features}

    matrix = np.zeros((n_rows, len(features)), dtype=float)
    discrete_mask = np.zeros(len(features), dtype=bool)
    unavailable: set[str] = set()

    for idx, col in enumerate(features):
        if col in numeric_cols:
            values = pd.to_numeric(X[col], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
            median = values.dropna().median() if values.notna().any() else np.nan
            if pd.isna(median):
                unavailable.add(col)
                matrix[:, idx] = 0.0
            else:
                matrix[:, idx] = values.fillna(float(median)).to_numpy(dtype=float)
                if values.nunique(dropna=True) < 2:
                    unavailable.add(col)
        else:
            matrix[:, idx] = _categorical_codes(X[col])
            discrete_mask[idx] = True
            if X[col].nunique(dropna=True) < 2:
                unavailable.add(col)

    if target_type == "classification":
        # Factorization preserves nominal labels without imposing an order.
        y_codes, _ = pd.factorize(y.astype(object), sort=False)
        estimator = mutual_info_classif
        kwargs: dict[str, Any] = {
            "discrete_features": discrete_mask,
            "random_state": random_state,
        }
    else:
        y_values = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float)
        estimator = mutual_info_regression
        kwargs = {
            "discrete_features": discrete_mask,
            "random_state": random_state,
        }

    # KNN MI estimators need fewer neighbors than observations. The estimate
    # itself remains noisy for small samples, which is called out in the report.
    kwargs["n_neighbors"] = max(1, min(int(n_neighbors), n_rows - 1))
    try:
        scores = estimator(matrix, y_codes if target_type == "classification" else y_values, **kwargs)
    except (ValueError, FloatingPointError) as exc:
        warnings.warn(
            f"Mutual-information estimation failed ({exc}); MI values are set to NaN.",
            RuntimeWarning,
            stacklevel=2,
        )
        return {col: float("nan") for col in features}

    result = {col: float(max(0.0, score)) for col, score in zip(features, scores)}
    for col in unavailable:
        result[col] = 0.0
    return result


def _recommend(
    target_type: TargetType,
    n_rows: int,
    n_features: int,
    numeric_cols: list[str],
    categorical_cols: list[str],
    high_cardinality_cols: list[str],
    class_count: int | None,
    imbalance_ratio: float | None,
) -> Recommendation:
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
            f"The largest class is about {imbalance_ratio:.1f}× the smallest; include class-sensitive metrics and threshold analysis."
        )

    encoding = []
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
        encoding.append("Scale numeric predictors for regularized linear models; tree models generally do not require feature scaling.")

    if target_type == "classification":
        if class_count == 2:
            encoding.append("For binary classification, report ROC-AUC and especially PR-AUC when the positive class is rare; select thresholds on validation data.")
        else:
            encoding.append("For multiclass classification, include macro-F1 and balanced accuracy alongside accuracy.")
    else:
        encoding.append("For regression, report MAE/RMSE and R²; inspect residuals and errors by important segments.")

    encoding.append("Keep imputation, encoding, scaling, and feature selection inside a Pipeline fitted separately within each training fold.")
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


def diagnose_and_recommend(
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
) -> DiagnosticReport:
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

    Returns
    -------
    DiagnosticReport
        DataFrames for feature-target diagnostics, feature-pair associations,
        and column quality, plus summary and a cautious recommendation.
    """
    features, forced_cats = _validate_inputs(
        df, features, target, target_type, categorical_features
    )
    if not 0 <= redundancy_threshold <= 1:
        raise ValueError("redundancy_threshold must be between 0 and 1.")
    if high_cardinality_threshold < 2:
        raise ValueError("high_cardinality_threshold must be >= 2.")
    if max_pairwise_features < 2:
        raise ValueError("max_pairwise_features must be >= 2.")
    if n_neighbors < 1:
        raise ValueError("n_neighbors must be >= 1.")

    X, y, _ = _prepare_analysis_frame(df, features, target, target_type)
    numeric_cols = [
        col for col in features
        if col not in forced_cats and _is_numeric_feature(X[col])
    ]
    categorical_cols = [col for col in features if col not in numeric_cols]

    mi_map = _mutual_information_scores(
        X, y, numeric_cols, categorical_cols, target_type, n_neighbors, random_state
    )

    target_rows: list[dict[str, Any]] = []
    for col in features:
        row: dict[str, Any] = {
            "Feature": col,
            "Type": "Numeric" if col in numeric_cols else "Categorical",
            "Missing Rate": float(X[col].isna().mean()),
            "Cardinality": int(X[col].nunique(dropna=True)),
            "Pearson r": np.nan,
            "Spearman rho": np.nan,
            "Eta": np.nan,
            "Bias-corrected Cramer's V": np.nan,
            "Theil's U (target | feature)": np.nan,
            "Mutual Information (nats)": mi_map.get(col, np.nan),
        }
        if col in numeric_cols and target_type == "regression":
            row["Pearson r"] = _safe_corr(X[col], y, "pearson")
            row["Spearman rho"] = _safe_corr(X[col], y, "spearman")
        elif col in numeric_cols and target_type == "classification":
            row["Eta"] = correlation_ratio(y.astype(object), X[col])
        elif col in categorical_cols and target_type == "regression":
            row["Eta"] = correlation_ratio(X[col].astype("object"), y)
        else:
            row["Bias-corrected Cramer's V"] = cramers_v_bias_corrected(
                X[col].astype("object"), y.astype("object")
            )
            row["Theil's U (target | feature)"] = theils_u(
                X[col].astype("object"), y.astype("object")
            )
        target_rows.append(row)

    feature_report = pd.DataFrame(target_rows)
    feature_report["MI Rank"] = feature_report["Mutual Information (nats)"].rank(
        method="min", ascending=False
    )
    feature_report["MI Percentile"] = feature_report["Mutual Information (nats)"].rank(
        pct=True, ascending=True
    )
    feature_report = feature_report.sort_values(
        ["Mutual Information (nats)", "Feature"],
        ascending=[False, True],
        na_position="last",
    ).reset_index(drop=True)

    # Limit quadratic work on wide data. The selected set is explicitly exposed
    # in summary so this cannot be mistaken for an exhaustive all-pairs scan.
    pair_features = list(features)
    pairwise_truncated = False
    if len(pair_features) > max_pairwise_features:
        pairwise_truncated = True
        top = feature_report.dropna(subset=["Mutual Information (nats)"])["Feature"].tolist()
        pair_features = top[:max_pairwise_features]
        if len(pair_features) < max_pairwise_features:
            remaining = [c for c in features if c not in pair_features]
            pair_features.extend(remaining[: max_pairwise_features - len(pair_features)])
        warnings.warn(
            f"There are {len(features)} predictors. Pair diagnostics are limited to "
            f"{len(pair_features)} predictors ranked by MI to bound O(p²) work.",
            RuntimeWarning,
            stacklevel=2,
        )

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
            pearson_abs = abs(_safe_corr(X[c1], X[c2], "pearson"))
            spearman_abs = abs(_safe_corr(X[c1], X[c2], "spearman"))
            vals = {"Pearson |r|": pearson_abs, "Spearman |rho|": spearman_abs}
            metric = max(vals, key=lambda key: vals[key] if pd.notna(vals[key]) else -1)
            score = vals[metric]
            relation = "Numeric–numeric"
        elif not is_num1 and not is_num2:
            metric = "Bias-corrected Cramer's V"
            score = cramers_v_bias_corrected(X[c1].astype("object"), X[c2].astype("object"))
            cramers_v_score = score
            u_2_given_1 = theils_u(X[c1].astype("object"), X[c2].astype("object"))
            u_1_given_2 = theils_u(X[c2].astype("object"), X[c1].astype("object"))
            relation = "Categorical–categorical"
        else:
            cat_col, num_col = (c1, c2) if not is_num1 else (c2, c1)
            metric = "Eta"
            score = correlation_ratio(X[cat_col].astype("object"), X[num_col])
            eta_score = score
            relation = "Categorical–numeric"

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
        columns=[
            "Feature 1", "Feature 2", "Relationship", "Metric", "Association",
            "Pearson |r|", "Spearman |rho|", "Eta", "Bias-corrected Cramer's V",
            "Theil U (Feature 2 | Feature 1)", "Theil U (Feature 1 | Feature 2)",
            "Flagged at threshold",
        ],
    )
    if not pair_report.empty:
        pair_report = pair_report.sort_values("Association", ascending=False, na_position="last").reset_index(drop=True)

    profile_rows: list[dict[str, Any]] = []
    for col in features:
        series = X[col]
        profile: dict[str, Any] = {
            "Feature": col,
            "Type": "Numeric" if col in numeric_cols else "Categorical",
            "Missing Count": int(series.isna().sum()),
            "Missing Rate": float(series.isna().mean()),
            "Unique Values": int(series.nunique(dropna=True)),
            "Unique Ratio": float(series.nunique(dropna=True) / max(len(X), 1)),
        }
        if col in numeric_cols:
            numeric_values = pd.to_numeric(series, errors="coerce").dropna()
            profile.update({
                "Mean": float(numeric_values.mean()) if not numeric_values.empty else np.nan,
                "Std": float(numeric_values.std()) if len(numeric_values) > 1 else np.nan,
                "Min": float(numeric_values.min()) if not numeric_values.empty else np.nan,
                "P25": float(numeric_values.quantile(0.25)) if not numeric_values.empty else np.nan,
                "Median": float(numeric_values.median()) if not numeric_values.empty else np.nan,
                "P75": float(numeric_values.quantile(0.75)) if not numeric_values.empty else np.nan,
                "Max": float(numeric_values.max()) if not numeric_values.empty else np.nan,
                "Most Frequent": np.nan,
                "Most Frequent Count": np.nan,
            })
        else:
            counts = series.dropna().value_counts()
            profile.update({
                "Mean": np.nan,
                "Std": np.nan,
                "Min": np.nan,
                "P25": np.nan,
                "Median": np.nan,
                "P75": np.nan,
                "Max": np.nan,
                "Most Frequent": str(counts.index[0]) if not counts.empty else np.nan,
                "Most Frequent Count": int(counts.iloc[0]) if not counts.empty else 0,
            })
        profile_rows.append(profile)

    column_report = pd.DataFrame(profile_rows).sort_values(
        ["Missing Rate", "Unique Values"], ascending=[False, False]
    ).reset_index(drop=True)

    high_card_cols = [
        col for col in categorical_cols
        if X[col].nunique(dropna=True) >= high_cardinality_threshold
    ]
    class_count: int | None = None
    imbalance_ratio: float | None = None
    if target_type == "classification":
        counts = y.value_counts(dropna=True)
        class_count = int(counts.size)
        imbalance_ratio = float(counts.max() / counts.min()) if counts.min() > 0 else None

    recommendation = _recommend(
        target_type,
        len(X),
        len(features),
        numeric_cols,
        categorical_cols,
        high_card_cols,
        class_count,
        imbalance_ratio,
    )

    notes = []
    if len(X) < 200:
        notes.append("Small sample: association estimates and MI rankings may be unstable.")
    if any(pd.api.types.is_datetime64_any_dtype(X[c]) for c in features):
        notes.append("Datetime columns are inferred as categorical; engineer time features before modelling.")
    if any(X[c].nunique(dropna=True) == 0 for c in features):
        notes.append("One or more predictors are entirely missing.")
    if pairwise_truncated:
        notes.append("Pairwise report is truncated to the MI-ranked feature subset; it is not exhaustive.")
    if target_type == "classification" and imbalance_ratio is not None and imbalance_ratio >= 10:
        notes.append("Class imbalance is substantial; accuracy alone is not an adequate evaluation metric.")

    summary = {
        "target": target,
        "target_type": target_type,
        "n_rows_used": int(len(X)),
        "n_rows_dropped_for_target": int(len(df) - len(X)),
        "n_features": int(len(features)),
        "n_numeric_features": int(len(numeric_cols)),
        "n_categorical_features": int(len(categorical_cols)),
        "categorical_share": float(len(categorical_cols) / len(features)),
        "high_cardinality_threshold": int(high_cardinality_threshold),
        "high_cardinality_features": high_card_cols,
        "class_count": class_count,
        "class_imbalance_ratio": imbalance_ratio,
        "redundancy_threshold": float(redundancy_threshold),
        "n_pairs_evaluated": int(len(pair_report)),
        "pairwise_truncated": pairwise_truncated,
        "pairwise_features_evaluated": pair_features,
        "n_pairs_flagged": int(pair_report["Flagged at threshold"].sum()) if not pair_report.empty else 0,
        "notes": notes,
    }
    return DiagnosticReport(feature_report, pair_report, column_report, summary, recommendation)


def _make_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    *,
    min_frequency: int | float,
    max_categories: int,
) -> ColumnTransformer:
    transformers = []
    if numeric_cols:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                ("scaler", StandardScaler(with_mean=False)),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_cols))
    if categorical_cols:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__", keep_empty_features=True)),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist",
                        min_frequency=min_frequency,
                        max_categories=max_categories,
                        sparse_output=True,
                    ),
                ),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def benchmark_candidates(
    df: pd.DataFrame,
    features: Sequence[str],
    target: str,
    target_type: TargetType,
    *,
    categorical_features: Sequence[str] | None = None,
    cv_splits: int = 5,
    random_state: int = 42,
    min_frequency: int | float = 0.01,
    max_categories: int = 100,
    tree_estimators: int = 200,
    cv: Any | None = None,
    groups: Sequence[Any] | None = None,
) -> BenchmarkReport:
    """Compare fixed baseline models using the exact same CV split strategy.

    All learned preprocessing lives inside the estimator Pipeline and is fit
    separately within each training fold. This is a baseline comparison, not a
    hyperparameter search. Supply a time-aware or group-aware ``cv`` splitter
    (and ``groups`` where required) when random folds do not reflect deployment.

    Classification ranking uses balanced accuracy. Binary tasks also include
    ROC-AUC and average precision; multiclass tasks include macro-F1.
    Regression reports MAE, RMSE, and R². Both fold-training and held-out-fold
    scores are returned so users can inspect generalization gaps; these are not
    final test-set estimates.
    """
    features, forced_cats = _validate_inputs(df, features, target, target_type, categorical_features)
    if cv_splits < 2:
        raise ValueError("cv_splits must be >= 2.")
    if tree_estimators < 10:
        raise ValueError("tree_estimators must be >= 10.")
    if max_categories < 2:
        raise ValueError("max_categories must be >= 2.")
    if isinstance(min_frequency, bool) or not isinstance(min_frequency, (int, float)):
        raise TypeError("min_frequency must be an integer count or a float fraction.")
    if isinstance(min_frequency, int) and min_frequency < 1:
        raise ValueError("Integer min_frequency must be >= 1.")
    if isinstance(min_frequency, float) and not 0.0 < min_frequency <= 1.0:
        raise ValueError("Float min_frequency must be in the interval (0, 1].")

    X, y, valid_positions = _prepare_analysis_frame(df, features, target, target_type)
    numeric_cols = [c for c in features if c not in forced_cats and _is_numeric_feature(X[c])]
    categorical_cols = [c for c in features if c not in numeric_cols]

    # Ensure each categorical column has one homogeneous representation and
    # keep missing values as np.nan for SimpleImputer inside the CV pipeline.
    for col in categorical_cols:
        X[col] = X[col].map(lambda value: str(value) if pd.notna(value) else np.nan).astype(object)
    for col in numeric_cols:
        X[col] = pd.to_numeric(X[col], errors="coerce").replace([np.inf, -np.inf], np.nan)

    aligned_groups = None
    if groups is not None:
        groups_array = np.asarray(groups)
        if len(groups_array) == len(df):
            aligned_groups = groups_array[valid_positions]
        elif len(groups_array) == len(X):
            aligned_groups = groups_array
        else:
            raise ValueError(
                "groups must have one value per original row or one value per row "
                "remaining after invalid targets are removed."
            )
        if pd.isna(aligned_groups).any():
            raise ValueError("groups contains missing values after target-row filtering.")

    if cv is None:
        if aligned_groups is not None:
            warnings.warn(
                "groups were supplied but the default KFold/StratifiedKFold splitter "
                "does not enforce group separation. Pass a group-aware splitter such as GroupKFold.",
                RuntimeWarning,
                stacklevel=2,
            )
        if target_type == "classification":
            class_counts = y.value_counts(dropna=True)
            min_class_count = int(class_counts.min())
            n_splits = min(cv_splits, min_class_count)
            if n_splits < 2:
                rare_classes = class_counts[class_counts < 2]
                rare_summary = ", ".join(
                    f"{str(label)!r}: {int(count)}"
                    for label, count in rare_classes.head(5).items()
                )
                numeric_target = pd.api.types.is_numeric_dtype(df[target])
                unique_share = float(y.nunique(dropna=True) / len(y)) if len(y) else 0.0
                task_hint = ""
                if numeric_target and unique_share > 0.5:
                    task_hint = (
                        f" The target is numeric with {y.nunique(dropna=True)} unique values "
                        f"among {len(y)} valid rows ({unique_share:.1%}); it may be a continuous "
                        "target. Select Regression in the dashboard, or pass --task regression "
                        "to the CLI, if that matches the prediction problem."
                    )
                raise ValueError(
                    "Stratified classification CV cannot run because at least one target class "
                    f"has fewer than 2 valid observations (rarest classes: {rare_summary}). "
                    "Every class needs at least 2 observations. Choose the correct target, "
                    "merge rare labels only when they are semantically equivalent, or collect "
                    f"more observations.{task_hint}"
                )
            if n_splits < cv_splits:
                warnings.warn(
                    f"cv_splits reduced from {cv_splits} to {n_splits} due to the smallest class count.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        else:
            n_splits = min(cv_splits, len(X))
            if n_splits < 2:
                raise ValueError("At least 2 valid target rows are required for CV.")
            cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    elif not hasattr(cv, "split"):
        raise TypeError("cv must be a scikit-learn-compatible splitter with a split method.")

    # Materialize once: all candidate models receive precisely identical folds,
    # even when a caller supplies a randomized splitter without a fixed seed.
    try:
        cv_indices = list(cv.split(X, y, aligned_groups))
    except TypeError:
        cv_indices = list(cv.split(X, y))
    if len(cv_indices) < 2:
        raise ValueError("The supplied CV splitter must generate at least 2 folds.")

    preprocessor = _make_preprocessor(
        numeric_cols,
        categorical_cols,
        min_frequency=min_frequency,
        max_categories=max_categories,
    )

    if target_type == "classification":
        model_specs = {
            "DummyClassifier": None,
            "LogisticRegression": LogisticRegression(max_iter=2_000, class_weight="balanced"),
            "RandomForestClassifier": RandomForestClassifier(
                n_estimators=tree_estimators, min_samples_leaf=2,
                class_weight="balanced", n_jobs=-1, random_state=random_state,
            ),
            "ExtraTreesClassifier": ExtraTreesClassifier(
                n_estimators=tree_estimators, min_samples_leaf=2,
                class_weight="balanced", n_jobs=-1, random_state=random_state,
            ),
            "HistGradientBoostingClassifier": HistGradientBoostingClassifier(
                max_iter=150, learning_rate=0.08, max_leaf_nodes=31,
                min_samples_leaf=10, l2_regularization=1.0,
                categorical_features=[False] * len(numeric_cols) + [True] * len(categorical_cols),
                class_weight="balanced", random_state=random_state,
            ),
        }
        from sklearn.dummy import DummyClassifier
        model_specs["DummyClassifier"] = DummyClassifier(strategy="prior")
        scoring: dict[str, Any] = {
            "balanced_accuracy": "balanced_accuracy",
            "f1_macro": "f1_macro",
        }
        if y.nunique() == 2:
            scoring["roc_auc"] = "roc_auc"
            scoring["average_precision"] = "average_precision"
    else:
        model_specs = {
            "DummyRegressor": None,
            "Ridge": Ridge(alpha=1.0),
            "RandomForestRegressor": RandomForestRegressor(
                n_estimators=tree_estimators, min_samples_leaf=2,
                n_jobs=-1, random_state=random_state,
            ),
            "ExtraTreesRegressor": ExtraTreesRegressor(
                n_estimators=tree_estimators, min_samples_leaf=2,
                n_jobs=-1, random_state=random_state,
            ),
            "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
                max_iter=150, learning_rate=0.08, max_leaf_nodes=31,
                min_samples_leaf=10, l2_regularization=1.0,
                categorical_features=[False] * len(numeric_cols) + [True] * len(categorical_cols),
                random_state=random_state,
            ),
        }
        from sklearn.dummy import DummyRegressor
        model_specs["DummyRegressor"] = DummyRegressor(strategy="mean")
        scoring = {
            "r2": "r2",
            "neg_mae": "neg_mean_absolute_error",
            "neg_rmse": "neg_root_mean_squared_error",
        }

    rows: list[dict[str, Any]] = []
    for model_name, estimator in model_specs.items():
        model_preprocessor = preprocessor
        if model_name.startswith("HistGradientBoosting"):
            # HGB has native categorical split support. OrdinalEncoder produces
            # integer category IDs, and the boolean mask makes HGB treat them
            # as nominal categories rather than ordered numeric quantities.
            hgb_transformers = []
            if numeric_cols:
                hgb_transformers.append((
                    "numeric",
                    SimpleImputer(strategy="median", keep_empty_features=True),
                    numeric_cols,
                ))
            if categorical_cols:
                hgb_cat_pipeline = Pipeline(steps=[
                    ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__", keep_empty_features=True)),
                    ("encoder", OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                        max_categories=255,
                    )),
                ])
                hgb_transformers.append(("categorical", hgb_cat_pipeline, categorical_cols))
            model_preprocessor = ColumnTransformer(
                hgb_transformers, remainder="drop", sparse_threshold=0.0
            )
        pipeline = Pipeline(
            steps=[
                ("preprocessor", model_preprocessor),
                ("model", estimator),
            ]
        )
        result = cross_validate(
            pipeline,
            X,
            y,
            cv=cv_indices,
            scoring=scoring,
            return_train_score=True,
            n_jobs=None,
            error_score=np.nan,
        )
        row: dict[str, Any] = {"Model": model_name}
        for metric in scoring:
            values = np.asarray(result[f"test_{metric}"], dtype=float)
            # sklearn's regression loss scorers are negated; report familiar,
            # positive MAE/RMSE values to users.
            if metric in ("neg_mae", "neg_rmse"):
                values = -values
                output_name = "MAE" if metric == "neg_mae" else "RMSE"
            else:
                output_name = metric.replace("_", " ").title()
            row[f"Mean {output_name}"] = float(np.nanmean(values)) if np.isfinite(values).any() else np.nan
            row[f"Std {output_name}"] = float(np.nanstd(values, ddof=1)) if np.isfinite(values).sum() > 1 else np.nan

            train_values = np.asarray(result[f"train_{metric}"], dtype=float)
            if metric in ("neg_mae", "neg_rmse"):
                train_values = -train_values
            train_mean = float(np.nanmean(train_values)) if np.isfinite(train_values).any() else np.nan
            row[f"Mean Train {output_name}"] = train_mean
            row[f"Std Train {output_name}"] = (
                float(np.nanstd(train_values, ddof=1)) if np.isfinite(train_values).sum() > 1 else np.nan
            )
            cv_mean = row[f"Mean {output_name}"]
            # Positive gap means the training folds score better than held-out folds.
            # For loss metrics, larger held-out error is the positive direction.
            if np.isfinite(train_mean) and np.isfinite(cv_mean):
                gap = (cv_mean - train_mean) if output_name in ("MAE", "RMSE") else (train_mean - cv_mean)
            else:
                gap = np.nan
            row[f"Train-CV Gap {output_name}"] = float(gap) if np.isfinite(gap) else np.nan
        row["Mean Fit Time (s)"] = float(np.nanmean(result["fit_time"]))
        row["Mean Score Time (s)"] = float(np.nanmean(result["score_time"]))
        row["Failed Folds"] = int(sum(not np.isfinite(v) for v in result[f"test_{next(iter(scoring))}"]))
        rows.append(row)

    scores = pd.DataFrame(rows)
    primary_metric = "Mean Balanced Accuracy" if target_type == "classification" else "Mean RMSE"
    scores = scores.sort_values(
        primary_metric,
        ascending=(target_type == "regression"),
        na_position="last",
    ).reset_index(drop=True)
    summary = {
        "target": target,
        "target_type": target_type,
        "n_rows": int(len(X)),
        "n_features": int(len(features)),
        "n_numeric_features": int(len(numeric_cols)),
        "n_categorical_features": int(len(categorical_cols)),
        "cv": type(cv).__name__,
        "cv_splits": int(len(cv_indices)),
        "identical_splits_for_all_models": True,
        "primary_metric": primary_metric,
        "selection_warning": "Baseline comparison only. Do not treat the top row as an unbiased final performance estimate if you use these same CV results to choose/tune a model.",
    }
    return BenchmarkReport(scores=scores, summary=summary)


def print_report(report: DiagnosticReport) -> None:
    """Print a compact, human-readable summary of a diagnostic report."""
    summary = report.summary
    print("=" * 78)
    print(f"DATASET DIAGNOSTICS — {summary['target_type'].upper()}")
    print("=" * 78)
    print(
        f"Rows used: {summary['n_rows_used']:,} | Features: {summary['n_features']} "
        f"(numeric={summary['n_numeric_features']}, categorical={summary['n_categorical_features']})"
    )
    print(f"High-cardinality categorical features: {summary['high_cardinality_features'] or 'None'}")
    print("\nFEATURE–TARGET REPORT (top by Mutual Information)")
    print(report.feature_report.to_string(index=False))
    print("\nFEATURE-PAIR ASSOCIATIONS")
    if report.pair_report.empty:
        print("No feature pairs to report.")
    else:
        print(report.pair_report.to_string(index=False))
    print("\nRECOMMENDATION")
    print(report.recommendation.primary_strategy)
    for candidate in report.recommendation.candidate_models:
        print(f"  - {candidate}")
    print("\nConfidence:", report.recommendation.confidence)
    print("=" * 78)


__all__ = [
    "BenchmarkReport",
    "DiagnosticReport",
    "Recommendation",
    "benchmark_candidates",
    "correlation_ratio",
    "cramers_v_bias_corrected",
    "diagnose_and_recommend",
    "print_report",
    "theils_u",
]
