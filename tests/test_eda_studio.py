import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from eda_studio import (
    benchmark_candidates,
    correlation_ratio,
    cramers_v_bias_corrected,
    diagnose_and_recommend,
    theils_u,
)


def make_classification_frame(n=240, seed=7):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    u = rng.uniform(-2, 2, size=n)
    category = rng.choice(["bronze", "silver", "gold"], size=n, p=[0.5, 0.3, 0.2])
    logit = 1.1 * x + 1.25 * (u**2 - 1.2) + 0.9 * (category == "gold")
    prob = 1 / (1 + np.exp(-logit))
    target = rng.binomial(1, prob)
    return pd.DataFrame(
        {
            "linear": x,
            "linear_copy": x + rng.normal(0, 0.01, size=n),
            "u_shape": u,
            "segment": category,
            "target": target,
        }
    )


def test_diagnostics_handle_missing_infinity_and_all_missing_features():
    frame = make_classification_frame()
    frame["all_missing"] = np.nan
    frame.loc[0, "linear"] = np.inf
    frame.loc[1:10, "segment"] = None

    report = diagnose_and_recommend(
        frame,
        ["linear", "linear_copy", "u_shape", "segment", "all_missing"],
        "target",
        "classification",
    )

    assert report.summary["n_rows_used"] == len(frame)
    assert report.feature_report["Mutual Information (nats)"].notna().all()
    all_missing_row = report.feature_report.set_index("Feature").loc["all_missing"]
    assert all_missing_row["Mutual Information (nats)"] == 0.0
    assert report.summary["n_pairs_flagged"] >= 1
    assert report.summary["notes"]
    assert "Eta" in report.pair_report.columns
    assert "Bias-corrected Cramer's V" in report.pair_report.columns


def test_explicit_categorical_override_for_integer_codes():
    frame = make_classification_frame()
    frame["region_code"] = np.where(frame["segment"].eq("gold"), 1, 0)
    report = diagnose_and_recommend(
        frame,
        ["linear", "region_code"],
        "target",
        "classification",
        categorical_features=["region_code"],
    )
    row = report.feature_report.set_index("Feature").loc["region_code"]
    assert row["Type"] == "Categorical"
    assert pd.notna(row["Bias-corrected Cramer's V"])


def test_cramers_v_is_bounded_and_zero_for_independent_contingency():
    rng = np.random.default_rng(10)
    x = pd.Series(rng.choice(["a", "b", "c"], size=2000))
    y = pd.Series(rng.choice(["x", "y"], size=2000))
    score = cramers_v_bias_corrected(x, y)
    assert 0.0 <= score <= 1.0
    assert cramers_v_bias_corrected(pd.Series(["a"] * 20), pd.Series(["x"] * 20)) == 0.0


def test_theils_u_is_directional_for_categorical_variables():
    feature = pd.Series(["id_1", "id_2", "id_3", "id_4", "id_5", "id_6"])
    target = pd.Series(["no", "no", "no", "yes", "yes", "yes"])
    assert theils_u(feature, target) == pytest.approx(1.0)
    assert theils_u(target, feature) < theils_u(feature, target)


def test_correlation_ratio_detects_group_mean_separation():
    groups = pd.Series(["low"] * 50 + ["high"] * 50)
    values = pd.Series([0.0] * 50 + [10.0] * 50)
    assert correlation_ratio(groups, values) == pytest.approx(1.0)


def test_diagnostics_validate_required_inputs():
    frame = make_classification_frame()
    with pytest.raises(ValueError, match="At least one feature"):
        diagnose_and_recommend(frame, [], "target", "classification")
    with pytest.raises(ValueError, match="not found"):
        diagnose_and_recommend(frame, ["missing"], "target", "classification")
    with pytest.raises(TypeError, match="sequence of column names"):
        diagnose_and_recommend(frame, "linear", "target", "classification")
    duplicate_columns = pd.concat([frame, frame[["linear"]]], axis=1)
    duplicate_columns.columns = list(frame.columns) + ["linear"]
    with pytest.raises(ValueError, match="unique column names"):
        diagnose_and_recommend(duplicate_columns, ["linear"], "target", "classification")
    with pytest.raises(ValueError, match="at least two target classes"):
        frame["single_class"] = 1
        diagnose_and_recommend(frame, ["linear"], "single_class", "classification")


def test_benchmark_runs_same_cv_strategy_for_linear_and_tree_baselines():
    frame = make_classification_frame(n=180)
    result = benchmark_candidates(
        frame,
        ["linear", "u_shape", "segment"],
        "target",
        "classification",
        cv_splits=3,
        tree_estimators=20,
    )
    assert set(result.scores["Model"]) == {
        "DummyClassifier",
        "LogisticRegression",
        "RandomForestClassifier",
        "ExtraTreesClassifier",
        "HistGradientBoostingClassifier",
    }
    assert result.summary["cv"] == "StratifiedKFold"
    assert result.scores["Mean Balanced Accuracy"].notna().all()
    assert result.scores["Mean Train Balanced Accuracy"].notna().all()
    assert "Train-CV Gap Balanced Accuracy" in result.scores.columns


def test_classification_benchmark_explains_singleton_classes_and_continuous_target_hint():
    frame = make_classification_frame(n=80)
    frame["target"] = np.arange(len(frame), dtype=float)

    with pytest.raises(ValueError, match="Stratified classification CV cannot run") as exc_info:
        benchmark_candidates(
            frame,
            ["linear", "u_shape", "segment"],
            "target",
            "classification",
            cv_splits=5,
            tree_estimators=20,
        )

    message = str(exc_info.value)
    assert "fewer than 2 valid observations" in message
    assert "numeric with 80 unique values among 80 valid rows" in message
    assert "Select Regression" in message


def test_group_cv_aligns_groups_after_invalid_target_rows_are_dropped():
    frame = make_classification_frame(n=180)
    frame.loc[[1, 7, 12], "target"] = np.nan
    groups = np.repeat(np.arange(18), 10)
    result = benchmark_candidates(
        frame,
        ["linear", "u_shape", "segment"],
        "target",
        "classification",
        cv=GroupKFold(n_splits=3),
        groups=groups,
        tree_estimators=20,
    )
    assert result.summary["cv"] == "GroupKFold"
    assert result.summary["cv_splits"] == 3
    assert result.summary["identical_splits_for_all_models"] is True
    assert result.scores["Mean Balanced Accuracy"].notna().all()
    assert result.scores["Mean Train Balanced Accuracy"].notna().all()
    assert "Train-CV Gap Balanced Accuracy" in result.scores.columns


def test_regression_diagnostics_and_benchmark():
    rng = np.random.default_rng(33)
    n = 180
    x = rng.normal(size=n)
    category = rng.choice(["a", "b", "c"], size=n)
    y = 2.0 * x + (category == "c") * 2.5 + rng.normal(0, 0.3, size=n)
    frame = pd.DataFrame({"x": x, "category": category, "target": y})

    report = diagnose_and_recommend(frame, ["x", "category"], "target", "regression")
    assert report.feature_report["Pearson r"].notna().sum() == 1
    assert report.feature_report["Eta"].notna().sum() == 1

    benchmark = benchmark_candidates(
        frame, ["x", "category"], "target", "regression", cv_splits=3, tree_estimators=20
    )
    assert "Mean RMSE" in benchmark.scores.columns
    assert "Mean Train RMSE" in benchmark.scores.columns
    assert "Train-CV Gap RMSE" in benchmark.scores.columns
    assert benchmark.summary["primary_metric"] == "Mean RMSE"
