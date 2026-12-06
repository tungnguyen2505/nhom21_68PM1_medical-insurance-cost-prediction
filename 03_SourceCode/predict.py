"""Dự đoán charges (USD) bằng pipeline đã huấn luyện trên sáu cột gốc."""

import argparse
import csv
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd


FEATURES = ["age", "sex", "bmi", "children", "smoker", "region"]
CATEGORIES = {
    "sex": ("female", "male"),
    "smoker": ("yes", "no"),
    "region": ("northeast", "northwest", "southeast", "southwest"),
}


def validate_input(data):
    """Nhận dict một người hoặc đường dẫn CSV; trả DataFrame đúng thứ tự cột.

    Yêu cầu đúng sáu cột, không thiếu giá trị. Tuổi và số con là số nguyên
    không âm, BMI > 0; không giới hạn theo min/max của tập huấn luyện.
    """
    if isinstance(data, dict):
        if any(not pd.api.types.is_scalar(value) for value in data.values()):
            raise ValueError("Dict phải chứa giá trị đơn cho từng đặc trưng.")
        frame = pd.DataFrame([data])
    elif isinstance(data, (str, Path)):
        with open(data, encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source, strict=True)
            try:
                header = next((row for row in reader if row), [])
                if len(header) != len(set(header)):
                    raise ValueError("CSV có tên cột trùng lặp.")
                rows = []
                for row in reader:
                    if not row:
                        continue
                    if len(row) != len(header):
                        raise ValueError(
                            f"Dòng {reader.line_num} của CSV có {len(row)} trường, "
                            f"tiêu đề có {len(header)}."
                        )
                    rows.append(row)
            except csv.Error as exc:
                raise ValueError(f"CSV sai định dạng ở dòng {reader.line_num}: {exc}") from exc
        frame = pd.DataFrame(rows, columns=header)
    else:
        raise ValueError("Đầu vào phải là dict hoặc đường dẫn CSV.")

    missing = [name for name in FEATURES if name not in frame.columns]
    extra = [name for name in frame.columns if name not in FEATURES]
    if missing or extra:
        raise ValueError(f"Sai cột đầu vào: thiếu {missing}, thừa {extra}.")
    if frame.empty:
        raise ValueError("Dữ liệu không có bản ghi.")
    frame = frame[FEATURES].copy()
    for name in FEATURES:
        if frame[name].isna().any():
            raise ValueError(f"Cột {name} có giá trị thiếu.")
    for name in ("age", "bmi", "children"):
        if frame[name].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"Cột {name} phải là số, không phải boolean.")
        try:
            values = pd.to_numeric(frame[name], errors="raise")
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Cột {name} phải là số.") from exc
        if np.iscomplexobj(values) or not np.isfinite(values).all():
            raise ValueError(f"Cột {name} phải là số thực hữu hạn.")
        if name == "bmi":
            valid = values > 0
        else:
            valid = (values >= 0) & (values % 1 == 0)
        if not valid.all():
            rule = "lớn hơn 0" if name == "bmi" else "nguyên không âm"
            raise ValueError(f"Cột {name} phải là số {rule}.")
        frame[name] = values
    for name, allowed in CATEGORIES.items():
        values = frame[name].map(
            lambda value: value.strip().lower() if isinstance(value, str) else value
        )
        if not values.isin(allowed).all():
            raise ValueError(f"Cột {name} chỉ nhận: {', '.join(allowed)}.")
        frame[name] = values
    return frame


def predict(data, model):
    """Trả ndarray charges theo thứ tự đầu vào (dict trả mảng một phần tử).

    model là pipeline đã fit, nhận sáu cột gốc và trả charges ở đơn vị USD.
    Tiền xử lý và hoàn nguyên log-target phải nằm trong pipeline đã lưu.
    """
    return _predict_frame(validate_input(data), model)


def _predict_frame(frame, model):
    predictions = np.asarray(model.predict(frame), dtype=float)
    if predictions.shape != (len(frame),) or not np.isfinite(predictions).all():
        raise ValueError("Mô hình phải trả một dự đoán hữu hạn cho mỗi bản ghi.")
    return predictions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path,
                        help="File joblib chứa pipeline; chỉ dùng file đáng tin cậy")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--json", help="JSON object chứa sáu đặc trưng của một người")
    source.add_argument("--csv", type=Path, help="CSV chứa sáu cột đầu vào")
    args = parser.parse_args(argv)
    try:
        if args.json is not None:
            data = json.loads(args.json)
            if not isinstance(data, dict):
                raise ValueError("--json phải là một đối tượng JSON chứa sáu trường của một hồ sơ.")
        else:
            data = args.csv
        # Kiểm tra dữ liệu trước khi nạp artifact và gọi mô hình.
        frame = validate_input(data)
        model = joblib.load(args.model)
        values = _predict_frame(frame, model)
    except Exception as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"predicted_charges": values.tolist()}, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
