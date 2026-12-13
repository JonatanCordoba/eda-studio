"""Modeling preprocessing for EDA Studio."""

from __future__ import annotations

from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


def make_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    *,
    min_frequency: int | float,
    max_categories: int,
) -> ColumnTransformer:
    """Construct fold-local numeric and categorical preprocessing."""
    transformers: list[tuple[str, BaseEstimator, list[str]]] = []
    if numeric_cols:
        numeric_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                ),
                ("scaler", StandardScaler(with_mean=False)),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_cols))
    if categorical_cols:
        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="constant", fill_value="__MISSING__", keep_empty_features=True
                    ),
                ),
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


def make_hgb_preprocessor(
    numeric_cols: list[str], categorical_cols: list[str]
) -> ColumnTransformer:
    """Construct native-category HGB preprocessing inside the fold pipeline."""
    hgb_transformers: list[tuple[str, BaseEstimator, list[str]]] = []
    if numeric_cols:
        hgb_transformers.append(
            (
                "numeric",
                SimpleImputer(strategy="median", keep_empty_features=True),
                numeric_cols,
            )
        )
    if categorical_cols:
        hgb_cat_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="constant", fill_value="__MISSING__", keep_empty_features=True
                    ),
                ),
                (
                    "encoder",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                        max_categories=255,
                    ),
                ),
            ]
        )
        hgb_transformers.append(("categorical", hgb_cat_pipeline, categorical_cols))
    model_preprocessor = ColumnTransformer(hgb_transformers, remainder="drop", sparse_threshold=0.0)
    return model_preprocessor
