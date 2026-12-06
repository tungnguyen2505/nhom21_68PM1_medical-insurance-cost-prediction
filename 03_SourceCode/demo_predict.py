"""Command-line prediction for the medical insurance cost demo.

Examples
--------
    python demo_predict.py
    python demo_predict.py --age 45 --sex male --bmi 35 --children 2 --smoker yes --region southeast
    python demo_predict.py --age 28 --bmi 22.5 --json
"""

from __future__ import annotations

import argparse
import json
import sys

import joblib
import pandas as pd

from model_utils import MAX_AGE, RAW_COLUMNS
from train_model import MODEL_PATH, train_and_save

SEX_LABELS = {"female": "Nữ", "male": "Nam"}
SMOKER_LABELS = {"no": "không hút thuốc", "yes": "có hút thuốc"}
REGIONS = ["northeast", "northwest", "southeast", "southwest"]


def load_bundle() -> dict:
    if not MODEL_PATH.exists():
        print("Chưa có mô hình, đang huấn luyện trên toàn bộ dữ liệu...", file=sys.stderr)
        return train_and_save(verbose=False)
    return joblib.load(MODEL_PATH)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Dự đoán chi phí bảo hiểm y tế từ hồ sơ cá nhân."
    )
    parser.add_argument("--age", type=int, default=30, help="Tuổi (18-64)")
    parser.add_argument(
        "--sex", choices=["female", "male"], default="female", help="Giới tính"
    )
    parser.add_argument("--bmi", type=float, default=25.0, help="BMI (15-55)")
    parser.add_argument(
        "--children", type=int, default=0, help="Số con / người phụ thuộc (0-5)"
    )
    parser.add_argument(
        "--smoker", choices=["no", "yes"], default="no", help="Có hút thuốc không"
    )
    parser.add_argument(
        "--region", choices=REGIONS, default="northeast", help="Khu vực cư trú"
    )
    parser.add_argument(
        "--json", action="store_true", help="In kết quả dạng JSON"
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if not 18 <= args.age <= MAX_AGE:
        parser.error("--age phải trong khoảng 18-64")
    if not 15 <= args.bmi <= 55:
        parser.error("--bmi phải trong khoảng 15-55")
    if not 0 <= args.children <= 5:
        parser.error("--children phải trong khoảng 0-5")

    record = pd.DataFrame(
        [
            {
                "age": args.age,
                "sex": args.sex,
                "bmi": args.bmi,
                "children": args.children,
                "smoker": args.smoker,
                "region": args.region,
            }
        ],
        columns=RAW_COLUMNS,
    )

    bundle = load_bundle()
    prediction = float(bundle["model"].predict(record)[0])
    metadata = bundle["metadata"]
    rmse = metadata["validation"]["test_rmse"]

    if args.json:
        print(
            json.dumps(
                {
                    "prediction_usd": round(prediction, 2),
                    "rmse_usd": rmse,
                    "model": metadata["model_name"],
                    "input": record.iloc[0].to_dict(),
                },
                ensure_ascii=False,
            )
        )
        return

    print(
        "Hồ sơ: "
        f"{args.age} tuổi · {SEX_LABELS[args.sex]} · BMI {args.bmi:.1f} · "
        f"{args.children} con · {SMOKER_LABELS[args.smoker]} · {args.region}"
    )
    print(f"Chi phí dự đoán: ${prediction:,.0f}")
    print(f"Sai số điển hình (RMSE test): ±${rmse:,.0f}")
    print(f"Mô hình: {metadata['model_name']}")


if __name__ == "__main__":
    main()
