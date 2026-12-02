# Mã nguồn (`03_SourceCode`)

Xem [README trang chủ](../README.md) để biết tổng quan đề tài, bảng kết quả tổng hợp, hướng dẫn cài đặt môi trường và thứ tự chạy toàn bộ notebook.

## Tổng quan thành phần

| Tệp / Thư mục | Mô tả |
| --- | --- |
| [requirements.txt](requirements.txt) | Thư viện ghim phiên bản chính xác (`==`), kiểm chứng trên Python `3.14.10` |
| [modeling_common.py](modeling_common.py) | Module dùng chung định nghĩa `engineer_features`, `build_pipeline`, `evaluate_models_cv` và cấu hình split/CV cố định |
| [models/best_model.joblib](models/best_model.joblib) | Full Pipeline tối ưu đã huấn luyện (`ElasticNet_tuned`: `feature_engineering` $\rightarrow$ `preprocessor` $\rightarrow$ `model`) |
| `models/stages/` | Artifact trung gian giữa các bước T11–T37 (`cleaned_insurance.csv`, `train_split.joblib`, `candidate_models.joblib`, `cv_selection.json`, `run_metadata.json`) |
| `reports/` | Kết quả CSV của Baseline, CV, Feature Ablation, Tuning, Test Comparison và `t36_reproducibility.json` |
| [predict.py](predict.py) | Module kiểm tra dữ liệu đầu vào (`validate_input`), dự đoán (`predict`) và CLI (`--model`, `--csv` / `--json`) |
| [test_predict.py](test_predict.py) | Bộ kiểm thử tích hợp `unittest` (6 test cases) kiểm tra CLI, Python API và các ca lỗi |
| [examples/new_customers.csv](examples/new_customers.csv) | 2 bản ghi mẫu để chạy thử dự đoán theo lô |
| `notebooks/` | `01_EDA_Preprocessing.ipynb`, chuỗi `T11_T15` $\rightarrow$ `T25` $\rightarrow$ `T31_T32` $\rightarrow$ `02_Modeling_Evaluation.ipynb`, `draft_N3_T33_ErrorAnalysis.ipynb`, `draft_Feature_Importance.ipynb`, `test.ipynb` và các notebook nháp |
| `figures/` | Biểu đồ PNG xuất ra từ EDA, Modeling, Error Analysis và Feature Importance |

---

## Cài đặt nhanh môi trường

Từ **thư mục gốc dự án** (sau khi tạo và kích hoạt môi trường ảo `.venv`):

```bash
python -m pip install --upgrade pip
python -m pip install -r 03_SourceCode/requirements.txt
```

---

## Quy trình chạy lại chuỗi Modeling & xuất `best_model.joblib`

Chạy tuần tự các notebook trong `03_SourceCode/notebooks/`:
1. [01_EDA_Preprocessing.ipynb](notebooks/01_EDA_Preprocessing.ipynb) — EDA toàn diện, xử lý trùng/outlier và kiểm tra tiền xử lý.
2. [T11_T15_Data_Baseline.ipynb](notebooks/T11_T15_Data_Baseline.ipynb) — kiểm tra độ bền Imputer, Feature Ablation, chia Train/Test phân tầng và Baseline.
3. [T25_Model_Selection_CV.ipynb](notebooks/T25_Model_Selection_CV.ipynb) — đánh giá & tinh chỉnh 21 ứng viên bằng 5-Fold CV, chọn mô hình tốt nhất theo CV RMSE.
4. [T31_T32_Test_Comparison.ipynb](notebooks/T31_T32_Test_Comparison.ipynb) — chấm điểm độc lập 1 lần trên Test holdout và lưu bảng so sánh đa chỉ số.
5. [02_Modeling_Evaluation.ipynb](notebooks/02_Modeling_Evaluation.ipynb) — xác minh tính tái lập (T36), refit toàn bộ Pipeline tối ưu trên Train, lưu [models/best_model.joblib](models/best_model.joblib) và kiểm tra nạp lại (T37).
6. [draft_N3_T33_ErrorAnalysis.ipynb](notebooks/draft_N3_T33_ErrorAnalysis.ipynb) & [draft_Feature_Importance.ipynb](notebooks/draft_Feature_Importance.ipynb) — phân tích lỗi trên Test và phân tích mức độ quan trọng đặc trưng.

---

## Dự đoán dữ liệu mới (`predict.py`)

### Quy tắc kiểm tra dữ liệu đầu vào (`validate_input`)

`predict.py` nhận `dict` một bản ghi hoặc đường dẫn tệp CSV. Đầu vào phải chứa **đúng 6 cột gốc** `age,sex,bmi,children,smoker,region` (không có cột `charges`, không trùng tên cột, không có giá trị thiếu):

| Cột | Ràng buộc hợp lệ | Chuẩn hóa tự động |
| --- | --- | --- |
| `age` | Số nguyên không âm ($\ge 0$), không nhận boolean | Ép kiểu số từ chuỗi số nếu hợp lệ |
| `children` | Số nguyên không âm ($\ge 0$), không nhận boolean | Ép kiểu số từ chuỗi số nếu hợp lệ |
| `bmi` | Số thực hữu hạn $> 0$, không nhận boolean | Ép kiểu số từ chuỗi số nếu hợp lệ |
| `sex` | `female`, `male` | Bỏ khoảng trắng đầu/cuối, chuyển chữ thường |
| `smoker` | `yes`, `no` | Bỏ khoảng trắng đầu/cuối, chuyển chữ thường |
| `region` | `northeast`, `northwest`, `southeast`, `southwest` | Bỏ khoảng trắng đầu/cuối, chuyển chữ thường |

- Không tự điền dữ liệu thiếu và không chặn ngưỡng theo min/max tập huấn luyện.
- Hàm `predict()` không tự huấn luyện lại mô hình và kiểm tra đầu ra phải là mảng 1 chiều hữu hạn cùng số bản ghi đầu vào.

### Yêu cầu khi dùng artifact `.joblib`

- Repository đã cung cấp sẵn [models/best_model.joblib](models/best_model.joblib) (được xây dựng từ [modeling_common.py](modeling_common.py)).
- Nếu thay bằng artifact tự huấn luyện khác, phải lưu **toàn bộ pipeline đã fit** (nhận 6 cột gốc và trả `charges` theo USD; nếu dùng log-target cần bọc `TransformedTargetRegressor`), mọi hàm tùy chỉnh phải nằm trong module `.py` import được, chỉ nạp file đáng tin cậy và dùng đúng phiên bản thư viện trong [requirements.txt](requirements.txt).

### Chạy qua CLI

Chạy từ **thư mục gốc dự án**:

```bash
# Dự đoán hàng loạt từ file CSV mẫu bằng best_model.joblib chính thức
python 03_SourceCode/predict.py \
  --model 03_SourceCode/models/best_model.joblib \
  --csv 03_SourceCode/examples/new_customers.csv

# Lưu kết quả JSON ra file
python 03_SourceCode/predict.py \
  --model 03_SourceCode/models/best_model.joblib \
  --csv 03_SourceCode/examples/new_customers.csv > predictions.json

# Dự đoán 1 bản ghi qua JSON (Linux / macOS Bash)
python 03_SourceCode/predict.py \
  --model 03_SourceCode/models/best_model.joblib \
  --json '{"age":27,"sex":"female","bmi":23.4,"children":1,"smoker":"no","region":"northeast"}'
```

Trên **Windows PowerShell**, escape dấu ngoặc kép trong chuỗi `--json`:

```powershell
python 03_SourceCode/predict.py `
  --model 03_SourceCode\models\best_model.joblib `
  --json '{\"age\":27,\"sex\":\"female\",\"bmi\":23.4,\"children\":1,\"smoker\":\"no\",\"region\":\"northeast\"}'
```

- **Đầu ra chuẩn (`stdout`):** JSON `{"predicted_charges": [6536.00334433834, 41104.04950224469]}` theo đúng thứ tự bản ghi đầu vào (exit code `0`).
- **Khi có lỗi:** ghi thông báo `Lỗi: ...` vào `stderr`, không in ra `stdout` và trả exit code `1`.

### Dùng trực tiếp trong Python

Khi `03_SourceCode` nằm trong đường dẫn import (`PYTHONPATH=03_SourceCode` hoặc thêm vào `sys.path` để nạp được cả `predict` lẫn `modeling_common`):

```python
import sys
from pathlib import Path
import joblib

sys.path.insert(0, str(Path("03_SourceCode").resolve()))
from predict import predict

model = joblib.load("03_SourceCode/models/best_model.joblib")

# Một khách hàng (dict)
customer = dict(
    age=27, sex="female", bmi=23.4, children=1, smoker="no", region="northeast"
)
charges = predict(customer, model)[0]

# Nhiều khách hàng (đường dẫn CSV)
charges_batch = predict("03_SourceCode/examples/new_customers.csv", model)
```

---

## Kiểm thử (`test_predict.py`)

Chạy từ **thư mục gốc dự án**:

```bash
python -m unittest discover -s 03_SourceCode -p "test_predict.py" -v
```

Bộ test tự huấn luyện một pipeline `GradientBoostingRegressor` thử nghiệm trên 80% dữ liệu sạch (seed `42`), lưu artifact vào thư mục tạm và gọi CLI ở tiến trình con mới:
- Kiểm tra 2 mẫu trong [examples/new_customers.csv](examples/new_customers.csv) qua cả `dict`, `CSV` và CLI, đối chiếu khớp kết quả gọi trực tiếp `model.predict()`.
- Kiểm tra chuẩn hóa chuỗi phân loại, ép kiểu chuỗi số và sắp xếp lại thứ tự cột đầu vào.
- Kiểm tra xử lý lỗi với đầu vào không hợp lệ, CSV hỏng/thiếu dữ liệu, JSON sai cú pháp, thiếu file mô hình và đầu ra mô hình chứa `NaN`.
