"""Modeling estimators for EDA Studio."""

from __future__ import annotations

from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge

from eda_studio.contracts import TargetType


def candidate_estimators(
    target_type: TargetType,
    numeric_cols: list[str],
    categorical_cols: list[str],
    tree_estimators: int,
    random_state: int,
) -> dict[str, BaseEstimator]:
    """Construct the existing fixed baselines; no estimator is fitted here."""
    if target_type == "classification":
        model_specs: dict[str, BaseEstimator] = {
            "DummyClassifier": DummyClassifier(strategy="prior"),
            "LogisticRegression": LogisticRegression(max_iter=2_000, class_weight="balanced"),
            "RandomForestClassifier": RandomForestClassifier(
                n_estimators=tree_estimators,
                min_samples_leaf=2,
                class_weight="balanced",
                n_jobs=-1,
                random_state=random_state,
            ),
            "ExtraTreesClassifier": ExtraTreesClassifier(
                n_estimators=tree_estimators,
                min_samples_leaf=2,
                class_weight="balanced",
                n_jobs=-1,
                random_state=random_state,
            ),
            "HistGradientBoostingClassifier": HistGradientBoostingClassifier(
                max_iter=150,
                learning_rate=0.08,
                max_leaf_nodes=31,
                min_samples_leaf=10,
                l2_regularization=1.0,
                categorical_features=[False] * len(numeric_cols) + [True] * len(categorical_cols),
                class_weight="balanced",
                random_state=random_state,
            ),
        }
    else:
        model_specs = {
            "DummyRegressor": DummyRegressor(strategy="mean"),
            "Ridge": Ridge(alpha=1.0),
            "RandomForestRegressor": RandomForestRegressor(
                n_estimators=tree_estimators,
                min_samples_leaf=2,
                n_jobs=-1,
                random_state=random_state,
            ),
            "ExtraTreesRegressor": ExtraTreesRegressor(
                n_estimators=tree_estimators,
                min_samples_leaf=2,
                n_jobs=-1,
                random_state=random_state,
            ),
            "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
                max_iter=150,
                learning_rate=0.08,
                max_leaf_nodes=31,
                min_samples_leaf=10,
                l2_regularization=1.0,
                categorical_features=[False] * len(numeric_cols) + [True] * len(categorical_cols),
                random_state=random_state,
            ),
        }
    return model_specs
