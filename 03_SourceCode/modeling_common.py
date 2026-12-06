"""Shared data, feature, preprocessing, and CV helpers for the staged notebooks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler


SOURCE_ROOT = Path(__file__).resolve().parent
RANDOM_SEED = 42
TEST_SIZE = 0.20
N_SPLITS = 5
ENGINEERED_FEATURES = frozenset(
    {"bmi_category", "age_group", "smoker_bmi", "obese_smoker", "age_squared"}
)
NUMERIC_INPUTS = ["age", "bmi", "children"]
BINARY_INPUTS = ["sex", "smoker"]
NOMINAL_INPUTS = ["region"]
DEFAULT_SCORING = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2",
}


def find_insurance_data():
    """Find the repository CSV in the supported source-code layouts."""
    candidates = [
        SOURCE_ROOT / "data" / "insurance.csv",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    expected = " or ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"insurance.csv not found; expected one of: {expected}")


def load_clean_data(data_path):
    """Load the source data and remove its exact duplicate row."""
    data = pd.read_csv(data_path).drop_duplicates().reset_index(drop=True)
    if "charges" not in data.columns:
        raise ValueError("The input dataset must contain a 'charges' target column.")
    if len(data) != 1337:
        raise ValueError(f"Expected 1,337 rows after deduplication; found {len(data)}.")
    return data


def split_insurance_data(clean_data):
    """Split deduplicated rows once by the project protocol, retaining row IDs."""
    return train_test_split(
        clean_data.drop(columns="charges"),
        clean_data["charges"],
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=clean_data["smoker"],
    )


def engineer_features(data, enabled_features=ENGINEERED_FEATURES):
    """Add deterministic features from input columns without using the target."""
    result = data.copy()
    if "bmi_category" in enabled_features:
        result["bmi_category"] = pd.cut(
            result["bmi"],
            [-np.inf, 18.5, 25, 30, 35, 40, np.inf],
            labels=["underweight", "normal", "overweight", "obesity_I", "obesity_II", "obesity_III"],
            right=False,
        ).astype(object)
    if "age_group" in enabled_features:
        result["age_group"] = pd.cut(
            result["age"],
            [-np.inf, 30, 45, 60, np.inf],
            labels=["under_30", "30_44", "45_59", "60_plus"],
            right=False,
        ).astype(object)

    smoker_indicator = result["smoker"].map({"no": 0.0, "yes": 1.0})
    if "smoker_bmi" in enabled_features:
        result["smoker_bmi"] = result["bmi"] * smoker_indicator
    if "obese_smoker" in enabled_features:
        missing_interaction = result["bmi"].isna() | smoker_indicator.isna()
        result["obese_smoker"] = (
            ((result["bmi"] >= 30) & (smoker_indicator == 1))
            .astype(float)
            .mask(missing_interaction)
        )
    if "age_squared" in enabled_features:
        result["age_squared"] = result["age"] ** 2
    return result


def build_pipeline(estimator, enabled_features=None):
    """Build the shared feature engineering and preprocessing pipeline."""
    enabled = set(ENGINEERED_FEATURES if enabled_features is None else enabled_features)
    numeric = NUMERIC_INPUTS + [
        name for name in ("smoker_bmi", "obese_smoker", "age_squared") if name in enabled
    ]
    nominal = NOMINAL_INPUTS + [
        name for name in ("bmi_category", "age_group") if name in enabled
    ]

    numeric_pipe = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    binary_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "mapping",
                OrdinalEncoder(
                    categories=[["female", "male"], ["no", "yes"]],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )
    nominal_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_pipe, numeric),
            ("binary", binary_pipe, BINARY_INPUTS),
            ("nominal", nominal_pipe, nominal),
        ]
    )
    return Pipeline(
        [
            (
                "feature_engineering",
                FunctionTransformer(
                    engineer_features,
                    kw_args={"enabled_features": enabled},
                    validate=False,
                ),
            ),
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )


def evaluate_models_cv(models, X_train, y_train, cv, scoring=None, searches=None):
    """Evaluate estimators with the supplied shared CV splitter."""
    scoring = DEFAULT_SCORING if scoring is None else scoring
    searches = {} if searches is None else searches
    rows = []
    for name, estimator in models.items():
        if name in searches:
            results = searches[name].cv_results_
            best_index = searches[name].best_index_
            rows.append(
                {
                    "model": name,
                    "cv_rmse_mean": -results["mean_test_rmse"][best_index],
                    "cv_rmse_std": results["std_test_rmse"][best_index],
                    "cv_mae_mean": -results["mean_test_mae"][best_index],
                    "cv_mae_std": results["std_test_mae"][best_index],
                    "cv_r2_mean": results["mean_test_r2"][best_index],
                    "cv_r2_std": results["std_test_r2"][best_index],
                }
            )
            continue
        scores = cross_validate(
            estimator,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
            return_train_score=False,
        )
        rows.append(
            {
                "model": name,
                "cv_rmse_mean": -scores["test_rmse"].mean(),
                "cv_rmse_std": scores["test_rmse"].std(),
                "cv_mae_mean": -scores["test_mae"].mean(),
                "cv_mae_std": scores["test_mae"].std(),
                "cv_r2_mean": scores["test_r2"].mean(),
                "cv_r2_std": scores["test_r2"].std(),
            }
        )
    return pd.DataFrame(rows).sort_values("cv_rmse_mean").reset_index(drop=True)
