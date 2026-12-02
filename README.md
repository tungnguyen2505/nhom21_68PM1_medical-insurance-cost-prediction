# Dự đoán chi phí bảo hiểm y tế cá nhân (Medical Insurance Cost Prediction)

**Medical Insurance Cost Prediction** là đề tài bài tập lớn môn Học máy, xây dựng bài toán hồi quy dự đoán chi phí y tế cá nhân (`charges`, đơn vị USD) từ 6 đặc trưng nhân khẩu học và sức khỏe trong bộ dữ liệu *Medical Cost Personal Datasets*.

> **Trạng thái trên nhánh `main`:** Toàn bộ nhánh làm việc của 4 thành viên (`TungNguyen`, `KieuTien`, `tran-tung`, và các commit của Khánh Tiến) đã được hợp nhất vào `main`. Đã hoàn thiện notebook EDA & tiền xử lý ([01_EDA_Preprocessing.ipynb](03_SourceCode/notebooks/01_EDA_Preprocessing.ipynb)), chuỗi modeling/CV/tuning/đánh giá Test ([T11_T15_Data_Baseline.ipynb](03_SourceCode/notebooks/T11_T15_Data_Baseline.ipynb) $\rightarrow$ [T25_Model_Selection_CV.ipynb](03_SourceCode/notebooks/T25_Model_Selection_CV.ipynb) $\rightarrow$ [T31_T32_Test_Comparison.ipynb](03_SourceCode/notebooks/T31_T32_Test_Comparison.ipynb) $\rightarrow$ [02_Modeling_Evaluation.ipynb](03_SourceCode/notebooks/02_Modeling_Evaluation.ipynb)), phân tích lỗi ([draft_N3_T33_ErrorAnalysis.ipynb](03_SourceCode/notebooks/draft_N3_T33_ErrorAnalysis.ipynb)), phân tích Feature Importance ([draft_Feature_Importance.ipynb](03_SourceCode/notebooks/draft_Feature_Importance.ipynb)), artifact mô hình tối ưu [03_SourceCode/models/best_model.joblib](03_SourceCode/models/best_model.joblib), module suy luận [03_SourceCode/predict.py](03_SourceCode/predict.py) kèm kiểm thử [03_SourceCode/test_predict.py](03_SourceCode/test_predict.py), và [03_SourceCode/requirements.txt](03_SourceCode/requirements.txt) ghim phiên bản chính xác. Các sản phẩm nộp cuối (báo cáo PDF ở `01_Report/`, slide ở `02_Slide/`, webapp/video demo T40–T41) đang tiếp tục hoàn thiện.

## Mục lục

- [Mục tiêu nghiên cứu](#mục-tiêu-nghiên-cứu)
- [Dữ liệu](#dữ-liệu)
- [Cấu trúc dự án](#cấu-trúc-dự-án)
- [Yêu cầu môi trường & Hướng dẫn cài đặt](#yêu-cầu-môi-trường--hướng-dẫn-cài-đặt)
- [Hướng dẫn chạy Notebook](#hướng-dẫn-chạy-notebook)
- [Hướng dẫn sử dụng `predict.py` và kiểm thử](#hướng-dẫn-sử-dụng-predictpy-và-kiểm-thử)
- [Tóm tắt kết quả thực nghiệm chính](#tóm-tắt-kết-quả-thực-nghiệm-chính)
- [Xử lý sự cố thường gặp](#xử-lý-sự-cố-thường-gặp)
- [Giới hạn & Trích dẫn dữ liệu](#giới-hạn--trích-dẫn-dữ-liệu)

---

## Mục tiêu nghiên cứu

- Khảo sát phân phối, tương quan, tương tác phi tuyến, bản ghi trùng lặp và giá trị ngoại lai của dữ liệu chi phí y tế cá nhân.
- Xây dựng quy trình tiền xử lý và kỹ nghệ đặc trưng (Feature Engineering) khép kín trong `Pipeline` + `ColumnTransformer` nhằm chống rò rỉ dữ liệu (*data leakage*).
- Huấn luyện, tinh chỉnh và so sánh đa mô hình hồi quy (Dummy Baseline, Linear, Ridge, Lasso, ElasticNet, k-NN, Decision Tree, Random Forest, Gradient Boosting, HistGradientBoosting, XGBoost) kèm thử nghiệm biến đổi mục tiêu `log(charges)`.
- Đánh giá mô hình bằng kiểm định chéo 5-Fold CV trên tập Train, chấm điểm độc lập 1 lần duy nhất trên tập Test (RMSE, MAE, $R^2$, MAPE), phân tích lỗi (*Error Analysis*), phân tích mức độ quan trọng đặc trưng (*Feature Importance*) và đóng gói pipeline suy luận (`best_model.joblib` + `predict.py`).

Dự án phục vụ mục đích học tập và nghiên cứu học thuật, **không** dùng để đưa ra quyết định định phí bảo hiểm hoặc tư vấn y tế thực tế.

---

## Dữ liệu

File [data/insurance.csv](data/insurance.csv) gồm **1.338 bản ghi và 7 cột** (không có giá trị thiếu). Sáu cột đầu là đặc trưng đầu vào; `charges` là biến mục tiêu liên tục.

| Cột | Kiểu | Giá trị / Ý nghĩa | Vai trò |
| --- | --- | --- | --- |
| `age` | Số nguyên | Tuổi của người được bảo hiểm chính (18–64 trong tập gốc) | Đầu vào |
| `sex` | Phân loại | Giới tính: `female`, `male` | Đầu vào |
| `bmi` | Số thực | Chỉ số khối cơ thể ($\text{kg/m}^2$, khoảng 15,96–53,13) | Đầu vào |
| `children` | Số nguyên | Số con hoặc người phụ thuộc được bảo hiểm (0–5) | Đầu vào |
| `smoker` | Phân loại | Tình trạng hút thuốc: `yes`, `no` | Đầu vào |
| `region` | Phân loại | Khu vực cư trú tại Mỹ: `northeast`, `northwest`, `southeast`, `southwest` | Đầu vào |
| `charges` | Số thực | Chi phí y tế cá nhân được tính bởi bảo hiểm (USD) | Mục tiêu (`y`) |

**Ghi nhận chất lượng dữ liệu từ EDA ([01_EDA_Preprocessing.ipynb](03_SourceCode/notebooks/01_EDA_Preprocessing.ipynb)):**
- Phát hiện **1 dòng trùng hoàn toàn** ở cả 7 cột (dòng 581 trùng dòng 195, `charges = 1639.5631`) $\rightarrow$ loại bỏ trước khi chia Train/Test, còn **1.337 bản ghi sạch** (`1.069 Train / 268 Test`, phân tầng theo `smoker`, `random_state=42`).
- Giữ nguyên toàn bộ giá trị `charges` cao (139 điểm vượt ngưỡng $1{,}5 \times \text{IQR}$ toàn cục, trong đó 97,8% là người hút thuốc và 96,4% béo phì) vì đây là phân nhóm rủi ro thật; thực nghiệm CV chứng minh loại hoặc cắt (*cap*) các điểm này làm tăng RMSE thêm 11–27%.

Dữ liệu được tải từ [Machine Learning with R datasets (GitHub)](https://github.com/stedy/Machine-Learning-with-R-datasets/blob/master/insurance.csv), khớp với bộ [Medical Cost Personal Datasets trên Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance). Xem chi tiết nguồn, bản quyền và ngày tải tại [data/README.md](data/README.md).

---

## Cấu trúc dự án

```text
.
├── 01_Report/                                    # Thư mục lưu báo cáo PDF (chờ nộp bản cuối)
├── 02_Slide/                                     # Thư mục lưu slide thuyết trình PDF (chờ nộp bản cuối)
├── 03_SourceCode/
│   ├── examples/
│   │   └── new_customers.csv                     # 2 mẫu khách hàng mới để chạy thử predict.py
│   ├── figures/                                  # Biểu đồ PNG xuất từ EDA, Modeling, Error Analysis & Feature Importance
│   │   └── eda_preprocessing/                    # 11 biểu đồ chuẩn xuất từ 01_EDA_Preprocessing.ipynb
│   ├── models/
│   │   ├── best_model.joblib                     # Full Pipeline tối ưu (ElasticNet_tuned) sẵn sàng cho predict.py
│   │   └── stages/                               # Dữ liệu sạch, split Train, candidate pipelines & metadata tái lập
│   ├── notebooks/
│   │   ├── 01_EDA_Preprocessing.ipynb            # EDA toàn diện, xử lý trùng/outlier, split & pipeline tiền xử lý (T05–T10, T16)
│   │   ├── T11_T15_Data_Baseline.ipynb           # Kiểm tra Imputer, Feature Ablation, Split T13, ColumnTransformer & Baseline (T11–T15)
│   │   ├── T25_Model_Selection_CV.ipynb          # Khung 5-Fold CV chung cho 21 ứng viên (Linear..XGBoost), tuning & curves (T25–T30)
│   │   ├── T31_T32_Test_Comparison.ipynb         # Đánh giá độc lập 1 lần trên Test holdout & bảng so sánh đa chỉ số (T31–T32)
│   │   ├── 02_Modeling_Evaluation.ipynb          # Xác minh tái lập (T36) & đóng gói/kiểm tra best_model.joblib (T37)
│   │   ├── draft_N3_T33_ErrorAnalysis.ipynb      # Phân tích lỗi chuyên sâu (Residual, Predicted vs Actual) trên best_model (T33, T35)
│   │   ├── draft_Feature_Importance.ipynb        # Permutation Importance (CV & Test), Tree MDI, hệ số tuyến tính & đối chiếu EDA (T34)
│   │   ├── test.ipynb                            # Thực nghiệm chi tiết T05, T08, Linear/Ridge/Lasso/ElasticNet, k-NN, DT, RF & tuning (T20–T23, T27–T28)
│   │   ├── draft_N3_EDA.ipynb                    # Bản nháp EDA chi tiết trước khi hoàn thiện 01_EDA_Preprocessing.ipynb
│   │   ├── draft_N3_EDA_T08_T09.ipynb            # Bản nháp tách riêng T08–T09
│   │   ├── draft_N3_Modeling_T24_T26.ipynb       # Bản nháp tách riêng Boosting & log(charges) (T24, T26)
│   │   ├── draft_N3_T29_Tuning.ipynb             # Bản nháp tách riêng RandomizedSearchCV nhóm Boosting (T29)
│   │   ├── draft_N3_T30_Curves.ipynb             # Bản nháp tách riêng Learning & Validation Curve (T30)
│   │   └── test_modeling.ipynb                   # Bản nháp modeling ban đầu trước khi tách chuỗi T11–T37
│   ├── reports/                                  # Bảng kết quả CSV (CV, ablation, tuning, Test) & t36_reproducibility.json
│   ├── modeling_common.py                        # Module Python dùng chung (FE, ColumnTransformer, Pipeline, CV) cho notebook & joblib
│   ├── predict.py                                # Module & CLI dự đoán charges (dict/CSV/JSON) có validate đầu vào (T38)
│   ├── test_predict.py                           # Bộ kiểm thử tích hợp unittest cho predict.py (6 test cases)
│   ├── requirements.txt                          # Danh sách thư viện ghim phiên bản chính xác (exact pin — T39)
│   └── README.md                                 # Tài liệu kỹ thuật chi tiết cho thư mục mã nguồn & predict.py
├── 04_Video_Demo/                                # Thư mục lưu video demo dự phòng (chờ cập nhật)
├── data/
│   ├── insurance.csv                             # Dữ liệu gốc (1.338 dòng × 7 cột, không chỉnh sửa trực tiếp)
│   └── README.md                                 # Mô tả nguồn và cấu trúc dữ liệu
└── README.md                                     # Tài liệu tổng quan và hướng dẫn sử dụng dự án
```

---

## Yêu cầu môi trường & Hướng dẫn cài đặt

### Phiên bản môi trường kiểm chứng

Toàn bộ các bước suy luận với `best_model.joblib`, kiểm thử `test_predict.py`, kiểm tra tái lập T36/T33 và notebook thực nghiệm đã được xác minh trên môi trường sau (chi tiết đầy đủ trong [03_SourceCode/requirements.txt](03_SourceCode/requirements.txt)):

| Thành phần | Phiên bản ghim | Vai trò chính |
| --- | --- | --- |
| **Python** | `3.14.10` *(artifact `best_model.joblib` tạo trên `3.13.3`, xác minh nạp khớp tuyệt đối trên `3.14.10`)* | Môi trường thực thi kiểm chứng |
| `numpy` / `pandas` / `scipy` | `2.5.4` / `3.1.1` / `1.18.1` | Xử lý bảng dữ liệu, tính toán toán học, kiểm định thống kê |
| `scikit-learn` / `xgboost` | `1.9.1` / `3.4.1` | Pipeline, tiền xử lý, mô hình hồi quy, CV, Permutation Importance |
| `joblib` / `cloudpickle` | `1.6.0` / `3.1.2` | Lưu và nạp toàn bộ pipeline mô hình |
| `matplotlib` / `seaborn` | `3.11.2` / `0.13.2` | Trực quan hóa dữ liệu và xuất hình báo cáo |
| `jupyter` / `notebook` / `jupyterlab` / `ipykernel` / `nbconvert` | `1.1.1` / `7.6.5` / `4.6.6` / `7.4.0` / `7.17.2` | Chạy notebook tương tác và thực thi tự động qua CLI |

> **Lưu ý về khả năng tái lập:** [03_SourceCode/requirements.txt](03_SourceCode/requirements.txt) chỉ ghim các thư viện trực tiếp với phiên bản chính xác (`==`), tương thích đa nền tảng Linux/macOS/Windows. Để nạp [03_SourceCode/models/best_model.joblib](03_SourceCode/models/best_model.joblib) không gặp cảnh báo không tương thích, hãy giữ đúng `scikit-learn==1.9.1` và `joblib==1.6.0`.

### Cài đặt từng bước

Mở terminal tại **thư mục gốc dự án**:

#### 1. Tải mã nguồn

```bash
git clone https://github.com/tungnguyen2505/nhom21_68PM1_medical-insurance-cost-prediction.git
cd nhom21_68PM1_medical-insurance-cost-prediction
```

#### 2. Tạo và kích hoạt môi trường ảo (`venv`)

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt / CMD):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

*(Nếu Windows PowerShell chặn thực thi script kích hoạt, chạy tạm thời `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` rồi kích hoạt lại.)*

#### 3. Cài đặt thư viện đúng phiên bản

```bash
python -m pip install --upgrade pip
python -m pip install -r 03_SourceCode/requirements.txt
```

#### 4. Đăng ký kernel Jupyter (khuyến nghị) & kiểm tra nhanh môi trường

```bash
python -m ipykernel install --user --name insurance-ml --display-name "Python (.venv Insurance ML)"

python -c "import sys, numpy, pandas, scipy, sklearn, xgboost, matplotlib, seaborn, joblib; print('Python:', sys.version.split()[0], '| sklearn:', sklearn.__version__, '| xgboost:', xgboost.__version__, '| pandas:', pandas.__version__)"
```

---

## Hướng dẫn chạy Notebook

### Thứ tự chạy chuỗi notebook chính (tái lập đầy đủ từ dữ liệu thô $\rightarrow$ `best_model.joblib`)

| Thứ tự | Notebook | Task | Vai trò & Đầu ra |
| :---: | --- | --- | --- |
| 1 | [01_EDA_Preprocessing.ipynb](03_SourceCode/notebooks/01_EDA_Preprocessing.ipynb) | T05–T10, T16 | EDA toàn diện, kiểm chứng loại trùng/outlier bằng CV, pipeline tiền xử lý; xuất 11 hình vào `03_SourceCode/figures/eda_preprocessing/` |
| 2 | [T11_T15_Data_Baseline.ipynb](03_SourceCode/notebooks/T11_T15_Data_Baseline.ipynb) | T11–T15 | Kiểm tra độ bền Imputer, Feature Ablation, chia Train/Test phân tầng chính thức & Baseline; lưu `models/stages/` và `reports/t15_baseline_cv_results.csv` |
| 3 | [T25_Model_Selection_CV.ipynb](03_SourceCode/notebooks/T25_Model_Selection_CV.ipynb) | T20–T30 | Đánh giá & tinh chỉnh 21 ứng viên (Linear/Ridge/Lasso/ElasticNet, k-NN, DT, RF, GB, HGB, XGBoost + log-target) bằng 5-Fold CV; lưu `reports/t25_cv_results.csv`, `models/stages/cv_selection.json` |
| 4 | [T31_T32_Test_Comparison.ipynb](03_SourceCode/notebooks/T31_T32_Test_Comparison.ipynb) | T31–T32 | Chấm điểm độc lập 1 lần trên Test holdout & xuất bảng so sánh đa chỉ số `reports/t31_t32_model_comparison.csv` |
| 5 | [02_Modeling_Evaluation.ipynb](03_SourceCode/notebooks/02_Modeling_Evaluation.ipynb) | T36–T37 | Xác minh tính tái lập (`reports/t36_reproducibility.json`), refit pipeline thắng CV trên Train và đóng gói [03_SourceCode/models/best_model.joblib](03_SourceCode/models/best_model.joblib) |
| 6 | [draft_N3_T33_ErrorAnalysis.ipynb](03_SourceCode/notebooks/draft_N3_T33_ErrorAnalysis.ipynb) | T33, T35 | Phân tích lỗi chuyên sâu (Actual vs Predicted, Residual Plot, sai số theo phân khúc `smoker × bmi`) trên chính `best_model.joblib` |
| 7 | [draft_Feature_Importance.ipynb](03_SourceCode/notebooks/draft_Feature_Importance.ipynb) | T34 | Permutation Importance (5-Fold CV & Test holdout), Tree MDI, hệ số tuyến tính/RidgeCV/LassoCV, đối chiếu EDA & Ablation CV; xuất 6 hình `fi_*.png` |

**Các notebook nghiên cứu chuyên sâu / bản nháp bổ sung:**
- [test.ipynb](03_SourceCode/notebooks/test.ipynb): thực nghiệm chi tiết các mô hình cơ sở & tinh chỉnh (T05, T08, T20–T23, T27–T28).
- [draft_N3_Modeling_T24_T26.ipynb](03_SourceCode/notebooks/draft_N3_Modeling_T24_T26.ipynb), [draft_N3_T29_Tuning.ipynb](03_SourceCode/notebooks/draft_N3_T29_Tuning.ipynb), [draft_N3_T30_Curves.ipynb](03_SourceCode/notebooks/draft_N3_T30_Curves.ipynb): phân tích tách riêng nhóm Boosting, log-target và Learning/Validation Curve.

### Cách 1: Chạy tương tác bằng JupyterLab / Jupyter Notebook

```bash
jupyter lab 03_SourceCode/notebooks
# Hoặc giao diện cổ điển:
# jupyter notebook 03_SourceCode/notebooks
```

Mở từng notebook theo thứ tự bảng trên, chọn kernel **`Python (.venv Insurance ML)`** rồi chạy **`Kernel → Restart & Run All`**.

### Cách 2: Chạy tự động qua dòng lệnh (không cần mở trình duyệt)

```bash
# Ví dụ chạy lại notebook EDA & Preprocessing
python -m jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=300 \
  03_SourceCode/notebooks/01_EDA_Preprocessing.ipynb

# Ví dụ chạy lại bước xác minh tái lập & đóng gói best_model.joblib (T36–T37)
python -m jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=300 \
  03_SourceCode/notebooks/02_Modeling_Evaluation.ipynb
```

> **Lưu ý về thư mục làm việc:** Các notebook tự tìm thư mục `03_SourceCode/` hoặc đọc `../../data/insurance.csv` khi chạy từ `03_SourceCode/notebooks/`. Riêng [03_SourceCode/modeling_common.py](03_SourceCode/modeling_common.py) chứa toàn bộ hàm `engineer_features` và `build_pipeline` để cả chuỗi notebook lẫn `joblib.load` dùng chung mà không bị lỗi `__main__`.

---

## Hướng dẫn sử dụng `predict.py` và kiểm thử

Module [03_SourceCode/predict.py](03_SourceCode/predict.py) sẵn sàng chạy ngay với artifact chính thức [03_SourceCode/models/best_model.joblib](03_SourceCode/models/best_model.joblib) (đóng gói đầy đủ `feature_engineering` $\rightarrow$ `preprocessor` $\rightarrow$ `ElasticNet_tuned`).

### 1. Quy ước đầu vào

Đầu vào bắt buộc có **đúng 6 cột gốc** `age`, `sex`, `bmi`, `children`, `smoker`, `region` (không có cột `charges`, không trùng cột, không thiếu giá trị):
- `age`, `children`: số nguyên không âm ($\ge 0$, không nhận boolean).
- `bmi`: số thực hữu hạn $> 0$.
- `sex`: `female` / `male`; `smoker`: `yes` / `no`; `region`: `northeast` / `northwest` / `southeast` / `southwest` *(tự bỏ khoảng trắng đầu/cuối và chuyển chữ thường)*.

### 2. Chạy dự đoán qua dòng lệnh (CLI)

Chạy trực tiếp từ **thư mục gốc dự án**:

**Dự đoán hàng loạt từ file CSV mẫu ([03_SourceCode/examples/new_customers.csv](03_SourceCode/examples/new_customers.csv)):**
```bash
python 03_SourceCode/predict.py \
  --model 03_SourceCode/models/best_model.joblib \
  --csv 03_SourceCode/examples/new_customers.csv
```

Kết quả thực tế đã kiểm chứng trên `stdout`:
```json
{"predicted_charges": [6536.00334433834, 41104.04950224469]}
```

Lưu kết quả ra tệp JSON:
```bash
python 03_SourceCode/predict.py \
  --model 03_SourceCode/models/best_model.joblib \
  --csv 03_SourceCode/examples/new_customers.csv > predictions.json
```

**Dự đoán một khách hàng qua JSON:**

- *Linux / macOS (Bash/Zsh):*
```bash
python 03_SourceCode/predict.py \
  --model 03_SourceCode/models/best_model.joblib \
  --json '{"age":27,"sex":"female","bmi":23.4,"children":1,"smoker":"no","region":"northeast"}'
```

- *Windows (PowerShell):*
```powershell
python 03_SourceCode/predict.py `
  --model 03_SourceCode\models\best_model.joblib `
  --json '{\"age\":27,\"sex\":\"female\",\"bmi\":23.4,\"children\":1,\"smoker\":\"no\",\"region\":\"northeast\"}'
```

Nếu đầu vào hoặc file mô hình lỗi, chương trình ghi `Lỗi: ...` ra `stderr`, giữ trống `stdout` và trả exit code `1`. Chỉ nạp file `.joblib` từ nguồn đáng tin cậy.

### 3. Gọi trực tiếp từ mã Python

```python
import sys
from pathlib import Path
import joblib

# Thêm 03_SourceCode vào sys.path để import predict và modeling_common (cho joblib.load)
sys.path.insert(0, str(Path("03_SourceCode").resolve()))
from predict import predict

model = joblib.load("03_SourceCode/models/best_model.joblib")

# Dự đoán 1 khách hàng (dict)
customer = {
    "age": 27,
    "sex": "female",
    "bmi": 23.4,
    "children": 1,
    "smoker": "no",
    "region": "northeast",
}
print(f"Chi phí dự đoán: {predict(customer, model)[0]:,.2f} USD")

# Dự đoán theo lô (CSV)
print("Dự đoán theo lô (USD):", predict("03_SourceCode/examples/new_customers.csv", model))
```

### 4. Chạy bộ kiểm thử tự động (`test_predict.py`)

```bash
python -m unittest discover -s 03_SourceCode -p "test_predict.py" -v
```

Kết quả kiểm chứng: `Ran 6 tests ... OK` (kiểm tra dict, CSV, CLI, chuẩn hóa đầu vào, thứ tự cột và toàn bộ ca lỗi). Xem chi tiết kỹ thuật tại [03_SourceCode/README.md](03_SourceCode/README.md).

---

## Tóm tắt kết quả thực nghiệm chính

### Bảng so sánh các mô hình tiêu biểu (từ [t31_t32_model_comparison.csv](03_SourceCode/reports/t31_t32_model_comparison.csv))

Chia dữ liệu chuẩn hóa: **1.337 dòng sạch** $\rightarrow$ **1.069 Train / 268 Test** (`stratify=smoker`, `random_state=42`). Lựa chọn mô hình khóa hoàn toàn theo **CV RMSE trung bình thấp nhất (5-Fold CV trên Train)** trước khi đánh giá tập Test một lần duy nhất:

| Mô hình | CV RMSE (USD) | CV MAE (USD) | CV $R^2$ | Test RMSE (USD) | Test MAE (USD) | Test $R^2$ | Chọn bởi CV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`ElasticNet_tuned`** | **4.598,35 ± 675,92** | 2.553,67 | **0,8499** | **3.378,88** | 2.014,25 | **0,9208** | **✓** |
| `Ridge_tuned` | 4.601,70 ± 674,55 | 2.551,98 | 0,8496 | 3.382,05 | 2.013,79 | 0,9207 | |
| `LinearRegression` (FE) | 4.618,98 ± 675,12 | 2.559,05 | 0,8484 | 3.392,74 | 2.014,73 | 0,9202 | |
| `XGBoost_default` | 4.729,73 ± 694,96 | 2.686,13 | 0,8413 | 3.501,88 | 2.146,55 | 0,9149 | |
| `HistGradientBoosting_log_randomized_search` | 4.767,00 ± 711,60 | **2.308,68** | 0,8390 | 3.299,15 | **1.598,33** | 0,9245 | |
| `KNN_tuned` | 4.836,96 ± 657,76 | 2.752,71 | 0,8343 | 3.692,72 | 2.242,35 | 0,9054 | |
| `RandomForest_tuned` | 4.845,94 ± 710,63 | 2.791,67 | 0,8322 | 3.650,35 | 2.227,46 | 0,9076 | |
| `DecisionTree_tuned` | 5.184,38 ± 848,90 | 2.989,84 | 0,8063 | 4.034,77 | 2.517,13 | 0,8871 | |
| `Dummy_mean` (Baseline) | 12.098,18 ± 1.238,04 | 9.155,46 | −0,0154 | 12.012,59 | 9.080,77 | −0,0010 | |

### Phát hiện cốt lõi (Feature Importance & Error Analysis)
- **Tương tác `smoker × bmi` là chìa khóa:** khi đưa đủ các đặc trưng kỹ nghệ từ EDA (`smoker_bmi`, `obese_smoker`, `age_squared`, `bmi_category`, `age_group`) vào `Pipeline`, nhóm tuyến tính điều chuẩn (`ElasticNet_tuned`, `Ridge_tuned`) đạt CV RMSE tốt nhất (~4.598 USD, giảm ~62% so với `Dummy_mean`), trong khi `HistGradientBoosting` dùng `log(charges)` đạt MAE thấp nhất (CV MAE 2.309 USD, Test MAE 1.598 USD).
- **Xếp hạng đặc trưng ([draft_Feature_Importance.ipynb](03_SourceCode/notebooks/draft_Feature_Importance.ipynb)):** `smoker` đứng #1 tuyệt đối (~64–66% tổng $\Delta\text{RMSE}$); `bmi` đứng #2 theo $\Delta\text{RMSE}$ (do bước nhảy ~20.000 USD tại $\text{BMI} \ge 30$ ở người hút thuốc); `age` đứng #2 theo $\Delta\text{MAE}$ (tác động cộng tính lên 100% mẫu); `children` có tác động dương nhỏ; `sex` và `region` gần như bằng 0 ngoài mẫu.
- **Phân tích lỗi ([draft_N3_T33_ErrorAnalysis.ipynb](03_SourceCode/notebooks/draft_N3_T33_ErrorAnalysis.ipynb)):** trên `ElasticNet_tuned`, nhóm *Hút thuốc + Béo phì* dự báo rất sát (RMSE = 1.714,57 USD), còn các ca sai số dương lớn nhất tập trung ở một ít ca *Không hút thuốc* nhưng chi phí thực tế đột biến (do bệnh nền/tai nạn không có trong 6 đặc trưng đầu vào).

---

## Xử lý sự cố thường gặp

| Vấn đề | Nguyên nhân thường gặp | Cách khắc phục |
| --- | --- | --- |
| `ModuleNotFoundError: No module named 'modeling_common'` khi nạp `best_model.joblib` trong Python | Chưa thêm `03_SourceCode` vào `sys.path` | Chạy qua CLI `python 03_SourceCode/predict.py ...` hoặc thêm `sys.path.insert(0, "03_SourceCode")` trước khi `joblib.load` |
| `ModuleNotFoundError` khi chạy cell trong Jupyter | Jupyter đang chọn kernel Python hệ thống thay vì `.venv` | Chạy `python -m ipykernel install --user --name insurance-ml` trong `.venv` và chọn đúng kernel |
| `FileNotFoundError` khi chạy `02_Modeling_Evaluation.ipynb` | Thiếu tệp trung gian trong `models/stages/` hoặc `reports/` | Chạy tuần tự `T11_T15` $\rightarrow$ `T25` $\rightarrow$ `T31_T32` $\rightarrow$ `02_Modeling_Evaluation` |
| Lỗi `InconsistentVersionWarning` khi nạp `.joblib` | Phiên bản `scikit-learn`/`joblib` khác môi trường huấn luyện | Cài đúng `03_SourceCode/requirements.txt` (`scikit-learn==1.9.1`, `joblib==1.6.0`) |
| Lỗi parse `--json` trên Windows PowerShell | PowerShell xử lý dấu ngoặc kép khác Bash | Escape `"` thành `\"` theo ví dụ PowerShell ở trên, hoặc dùng tùy chọn `--csv` |

---

## Giới hạn & Trích dẫn dữ liệu

### Giới hạn
Bộ dữ liệu có kích thước nhỏ (1.337 bản ghi sạch) và thiếu thông tin về thời điểm thu thập, bệnh nền, tiền sử điều trị hay tai nạn — vốn là nguyên nhân gây ra phần nhiễu không giải thích được ở nhóm không hút thuốc có chi phí cao. Kết quả trên bộ dữ liệu Mỹ này không tự động đại diện cho chi phí y tế hiện nay hay bối cảnh Việt Nam. Cần phân biệt `charges` (chi phí y tế được bảo hiểm ghi nhận) với phí bảo hiểm phải đóng, tiền tự chi trả hoặc khoản bồi thường.

### Trích dẫn dữ liệu
Khi trích dẫn trong báo cáo hoặc slide, vui lòng ghi rõ nguồn gốc, liên kết và ngày truy cập (xem chi tiết tại [data/README.md](data/README.md)):
- Brett Lantz, *Machine Learning with R*, Packt Publishing — file tải từ [stedy/Machine-Learning-with-R-datasets](https://github.com/stedy/Machine-Learning-with-R-datasets/blob/master/insurance.csv) (đối chiếu khớp với [Kaggle Medical Cost Personal Datasets](https://www.kaggle.com/datasets/mirichoi0218/insurance)).
