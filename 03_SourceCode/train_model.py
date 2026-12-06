"""Train the champion Random Forest and persist it for the demo.

Run from `03_SourceCode/`:

    python train_model.py

The deployed model is retrained on 100% of the cleaned data (1,337 rows)
after model selection.  The holdout metrics stored in the metadata come
from the T28 notebook at Git revision a09c436 (20% test, seed 42,
unstratified). The consolidated modeling notebook uses a stratified split.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib

from model_utils import (
    RAW_COLUMNS,
    TARGET_COLUMN,
    build_pipeline,
    feature_names,
    load_dataset,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "demo_random_forest.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

# Single holdout evaluation of the champion in the notebook (T28).
VALIDATION = {
    "cv_rmse": 4590.31,
    "cv_mae": 2611.75,
    "cv_r2": 0.8431,
    "test_rmse": 4311.08,
    "test_mae": 2467.26,
    "test_r2": 0.8989,
    "test_mape_pct": 30.82,
    "note": (
        "Chỉ số holdout 20% lấy từ notebook T28. Mô hình triển khai được "
        "huấn luyện lại trên 100% dữ liệu đã làm sạch."
    ),
}


def train_and_save(verbose: bool = True) -> dict:
    """Fit the pipeline on all cleaned rows and save model + metadata."""
    df = load_dataset()
    X = df.drop(columns=TARGET_COLUMN)
    y = df[TARGET_COLUMN]

    model = build_pipeline()
    model.fit(X, y)

    names = feature_names(model)
    importances = model.named_steps["model"].feature_importances_
    importance = sorted(
        ({"feature": name, "importance": round(float(value), 6)}
         for name, value in zip(names, importances)),
        key=lambda item: item["importance"],
        reverse=True,
    )

    metadata = {
        "model_name": "Random Forest (T28 tuned)",
        "algorithm": "RandomForestRegressor",
        "params": {
            key: value
            for key, value in model.named_steps["model"].get_params().items()
            if key not in {"verbose"}
        },
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_rows": int(len(df)),
        "raw_features": RAW_COLUMNS,
        "target": "charges (USD)",
        "n_features_after_preprocessing": len(names),
        "features_after_preprocessing": names,
        "validation": VALIDATION,
        "feature_importance": importance,
        "target_stats": {
            "mean": float(y.mean()),
            "median": float(y.median()),
            "min": float(y.min()),
            "max": float(y.max()),
        },
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {"model": model, "metadata": metadata}
    joblib.dump(bundle, MODEL_PATH, compress=3)
    METADATA_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if verbose:
        size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
        print(f"Đã huấn luyện trên {len(df):,} dòng.")
        print(f"Model : {MODEL_PATH} ({size_mb:.2f} MB)")
        print(f"Meta  : {METADATA_PATH}")
        print("Top 5 feature importance:")
        for item in importance[:5]:
            print(f"  - {item['feature']}: {item['importance']:.4f}")

    return bundle


if __name__ == "__main__":
    train_and_save()
