"""Shared feature engineering and model pipeline for the insurance demo.

The demo retains the feature partitions from the historical T28 experiment.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RANDOM_STATE = 42
MAX_AGE = 64
TARGET_COLUMN = "charges"
RAW_COLUMNS = ["age", "sex", "bmi", "children", "smoker", "region"]
NUM_COLS = ["age", "bmi", "children", "smoker_bmi"]
CAT_COLS = ["sex", "smoker", "region", "bmi_category", "age_group"]

# Best hyper-parameters from T28 (RandomizedSearchCV, 5-fold CV on train).
BEST_RF_PARAMS = {
    "n_estimators": 500,
    "max_depth": 20,
    "max_features": 0.5,
    "max_samples": 0.85,
    "min_samples_split": 10,
    "min_samples_leaf": 8,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}


def add_demo_features(
    data: pd.DataFrame,
    *,
    age_bins=(18, 25, 35, 45, 55, np.inf),
    age_labels=("18-24", "25-34", "35-44", "45-54", "55+"),
) -> pd.DataFrame:
    """Create the three engineered features used by the model."""
    out = data.copy()
    out["bmi_category"] = pd.cut(
        out["bmi"],
        bins=[0, 18.5, 25, 30, np.inf],
        labels=["underweight", "normal", "overweight", "obese"],
        right=False,
    ).astype(str)
    out["age_group"] = pd.cut(
        out["age"],
        bins=age_bins,
        labels=age_labels,
        right=False,
    ).astype(str)
    out["smoker_bmi"] = out["bmi"] * (out["smoker"] == "yes").astype(int)
    return out


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    """Read older joblib pipelines whose fitted encoder expects the original keys."""
    return add_demo_features(
        data, age_bins=(17, 25, 35, 45, 55, np.inf),
        age_labels=("18-25", "26-35", "36-45", "46-55", "56+"),
    )


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore", drop="first", sparse_output=False
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric_pipe, NUM_COLS),
            ("cat", categorical_pipe, CAT_COLS),
        ]
    )


def build_pipeline(model=None) -> Pipeline:
    """FE -> impute/scale/encode -> model, all inside one Pipeline."""
    if model is None:
        model = RandomForestRegressor(**BEST_RF_PARAMS)
    return Pipeline(
        [
            ("features", FunctionTransformer(add_demo_features)),
            ("prep", build_preprocessor()),
            ("model", model),
        ]
    )


def load_dataset(path: str | Path | None = None) -> pd.DataFrame:
    """Load the raw dataset and drop the one fully duplicated row."""
    if path is None:
        path = Path(__file__).resolve().parent / "data" / "insurance.csv"
    df = pd.read_csv(path)
    return df.drop_duplicates().reset_index(drop=True)


def feature_names(pipeline: Pipeline) -> list[str]:
    """Human-readable feature names after the ColumnTransformer."""
    prep = pipeline.named_steps["prep"]
    return [
        name.replace("num__", "").replace("cat__", "")
        for name in prep.get_feature_names_out()
    ]
