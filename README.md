# Dự đoán chi phí bảo hiểm y tế cá nhân (Medical Insurance Cost Prediction)

**Medical Insurance Cost Prediction** là đề tài bài tập lớn môn Học máy, xây dựng bài toán hồi quy dự đoán chi phí y tế cá nhân (`charges`, đơn vị USD) từ 6 đặc trưng nhân khẩu học và sức khỏe trong bộ dữ liệu *Medical Cost Personal Datasets*.

> **Trạng thái hiện tại:** Đã hoàn thiện dữ liệu, các notebook thực nghiệm (EDA, xử lý dữ liệu trùng/outlier, huấn luyện & tinh chỉnh mô hình, đường cong học/kiểm định, phân tích mức độ quan trọng đặc trưng), 17 biểu đồ trực quan, file [03_SourceCode/requirements.txt](03_SourceCode/requirements.txt) ghim phiên bản chính xác, cùng module dự đoán [03_SourceCode/predict.py](03_SourceCode/predict.py) và bộ kiểm thử tích hợp [03_SourceCode/test_predict.py](03_SourceCode/test_predict.py). Notebook tổng hợp `01_EDA_Preprocessing.ipynb` đã có EDA, làm sạch, chia train/test và pipeline tiền xử lý; `02_Modeling_Evaluation.ipynb` vẫn chờ hợp nhất bản cuối từ các nhánh làm việc của nhóm; chưa có artifact `.joblib` chính thức đi kèm trong repository.

## Mục lục

- [Mục tiêu nghiên cứu](#mục-tiêu-nghiên-cứu)
- [Dữ liệu](#dữ-liệu)
- [Cấu trúc dự án](#cấu-trúc-dự-án)
- [Yêu cầu môi trường & Hướng dẫn cài đặt](#yêu-cầu-môi-trường--hướng-dẫn-cài-đặt)
- [Hướng dẫn chạy Notebook](#hướng-dẫn-chạy-notebook)
- [Hướng dẫn sử dụng `predict.py` và kiểm thử](#hướng-dẫn-sử-dụng-predictpy-và-kiểm-thử)
- [Quy trình thực nghiệm & Phát hiện chính](#quy-trình-thực-nghiệm--phát-hiện-chính)
- [Xử lý sự cố thường gặp](#xử-lý-sự-cố-thường-gặp)
- [Giới hạn & Trích dẫn dữ liệu](#giới-hạn--trích-dẫn-dữ-liệu)

---

## Mục tiêu nghiên cứu

- Khảo sát phân phối, tương quan, tương tác phi tuyến, bản ghi trùng lặp và giá trị ngoại lai của dữ liệu chi phí y tế cá nhân.
- Xây dựng quy trình tiền xử lý và kỹ nghệ đặc trưng (Feature Engineering) khép kín trong `Pipeline` nhằm chống rò rỉ dữ liệu (*data leakage*).
- Huấn luyện, tinh chỉnh và so sánh nhiều họ mô hình hồi quy (tuyến tính, điều chuẩn Ridge/Lasso, Random Forest, Gradient Boosting, HistGradientBoosting, XGBoost) kèm biến đổi mục tiêu `log(charges)`.
- Đánh giá mô hình bằng kiểm định chéo (5-Fold CV) và tập kiểm thử độc lập (MAE, RMSE, $R^2$); giải thích mô hình qua Permutation Importance, Tree MDI và hệ số hồi quy; đóng gói giao diện dự đoán `predict.py` có kiểm tra hợp lệ đầu vào.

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

**Ghi nhận chất lượng dữ liệu từ EDA:**
- Phát hiện **1 dòng trùng hoàn toàn** ở cả 7 cột (dòng 581 trùng dòng 195, `charges = 1639.5631`) $\rightarrow$ loại bỏ trước khi chia Train/Test, còn **1.337 bản ghi sạch**.
- Giữ nguyên toàn bộ giá trị `charges` cao (139 điểm vượt ngưỡng $1{,}5 \times \text{IQR}$ toàn cục, trong đó 97,8% là người hút thuốc và 96,4% béo phì) vì đây là phân nhóm rủi ro thật; thực nghiệm CV chứng minh loại hoặc cắt (*cap*) các điểm này làm tăng RMSE thêm 11–27%.

Dữ liệu được tải từ [Machine Learning with R datasets (GitHub)](https://github.com/stedy/Machine-Learning-with-R-datasets/blob/master/insurance.csv), khớp với bộ [Medical Cost Personal Datasets trên Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance). Xem chi tiết nguồn, bản quyền và ngày tải tại [data/README.md](data/README.md).

---

## Cấu trúc dự án

```text
.
├── 01_Report/                                    # Thư mục lưu báo cáo (chờ cập nhật)
├── 02_Slide/                                     # Thư mục lưu slide thuyết trình (chờ cập nhật)
├── 03_SourceCode/
│   ├── examples/
│   │   └── new_customers.csv                     # 2 mẫu khách hàng mới để chạy thử predict.py
│   ├── figures/                                  # 17 biểu đồ PNG xuất từ EDA & Feature Importance
│   ├── models/                                   # Thư mục lưu artifact .joblib khi đóng gói mô hình cuối
│   ├── notebooks/
│   │   ├── 01_EDA_Preprocessing.ipynb            # EDA, làm sạch, chia train/test và pipeline tiền xử lý
│   │   ├── 02_Modeling_Evaluation.ipynb          # Khung notebook Modeling tổng hợp (chờ hợp nhất bản cuối)
│   │   ├── draft_N3_EDA.ipynb                    # EDA hoàn chỉnh: target, từng biến, tương tác, trùng & outlier
│   │   ├── draft_N3_EDA_T08_T09.ipynb            # Phân tích biến phân loại, tương quan & tương tác (T08–T09)
│   │   ├── draft_N3_Modeling_T24_T26.ipynb       # So sánh Random Forest vs Boosting & log(charges) (T24, T26)
│   │   ├── draft_N3_T29_Tuning.ipynb             # Tinh chỉnh siêu tham số RandomizedSearchCV cho Boosting (T29)
│   │   ├── draft_N3_T30_Curves.ipynb             # Learning Curve & Validation Curve chẩn đoán bias–variance (T30)
│   │   └── draft_Feature_Importance.ipynb        # Permutation Importance, Tree MDI, hệ số tuyến tính & đối chiếu EDA
│   ├── predict.py                                # Module & CLI dự đoán charges (dict/CSV/JSON) có validate đầu vào
│   ├── test_predict.py                           # Bộ kiểm thử tích hợp unittest cho predict.py (6 test cases)
│   ├── requirements.txt                          # Danh sách thư viện ghim phiên bản chính xác (exact pin)
│   └── README.md                                 # Tài liệu kỹ thuật chi tiết cho predict.py và kiểm thử
├── 04_Video_Demo/                                # Thư mục lưu video minh họa (chờ cập nhật)
├── data/
│   ├── insurance.csv                             # Dữ liệu gốc (1.338 dòng × 7 cột, không chỉnh sửa trực tiếp)
│   └── README.md                                 # Mô tả nguồn và cấu trúc dữ liệu
└── README.md                                     # Tài liệu tổng quan và hướng dẫn sử dụng dự án
```

*(Các thư mục rỗng có thể không hiển thị trên GitHub vì Git chỉ theo dõi tệp.)*

---

## Yêu cầu môi trường & Hướng dẫn cài đặt

### Phiên bản môi trường kiểm chứng

Toàn bộ notebook thực nghiệm và bộ kiểm thử `test_predict.py` đã được chạy và xác minh trên môi trường sau (phiên bản chi tiết nằm tại [03_SourceCode/requirements.txt](03_SourceCode/requirements.txt)):

| Thành phần | Phiên bản ghim | Vai trò chính |
| --- | --- | --- |
| **Python** | `3.14.10` | Môi trường thực thi kiểm chứng |
| `numpy` / `pandas` / `scipy` | `2.5.4` / `3.1.1` / `1.18.1` | Xử lý bảng dữ liệu, biến đổi toán học, kiểm định thống kê |
| `scikit-learn` / `xgboost` | `1.9.1` / `3.4.1` | Pipeline, tiền xử lý, mô hình hồi quy, CV, Permutation Importance |
| `joblib` / `cloudpickle` | `1.6.0` / `3.1.2` | Lưu và nạp pipeline mô hình |
| `matplotlib` / `seaborn` | `3.11.2` / `0.13.2` | Trực quan hóa dữ liệu và xuất hình báo cáo |
| `jupyter` / `notebook` / `jupyterlab` / `ipykernel` / `nbconvert` | `1.1.1` / `7.6.5` / `4.6.6` / `7.4.0` / `7.17.2` | Chạy notebook tương tác và thực thi tự động qua CLI |

> **Lưu ý về khả năng tái lập:** Các thư viện trong [03_SourceCode/requirements.txt](03_SourceCode/requirements.txt) được ghim phiên bản chính xác (`==`) và chỉ chứa các gói trực tiếp (tương thích đa nền tảng Linux/macOS/Windows). Khi nạp lại artifact `.joblib`, cần dùng cùng phiên bản Python, `scikit-learn`, `numpy` và `joblib` như lúc huấn luyện để tránh cảnh báo hoặc lỗi giải tuần tự.

### Cài đặt từng bước

Mở terminal tại **thư mục gốc dự án** sau khi tải mã nguồn về:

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
# Đăng ký kernel từ môi trường ảo vừa tạo
python -m ipykernel install --user --name insurance-ml --display-name "Python (.venv Insurance ML)"

# Kiểm tra nhanh phiên bản các thư viện lõi
python -c "import sys, numpy, pandas, scipy, sklearn, xgboost, matplotlib, seaborn, joblib; print('Python:', sys.version.split()[0], '| sklearn:', sklearn.__version__, '| xgboost:', xgboost.__version__, '| pandas:', pandas.__version__)"
```

---

## Hướng dẫn chạy Notebook

### Danh sách notebook và thứ tự chạy khuyến nghị

| Thứ tự | Notebook | Nội dung chính | Đầu ra / Ghi chú |
| :---: | --- | --- | --- |
| 1 | [01_EDA_Preprocessing.ipynb](03_SourceCode/notebooks/01_EDA_Preprocessing.ipynb) | EDA, loại dòng trùng, kiểm chứng outlier, chia train/test và pipeline impute/scale/one-hot với đặc trưng tương tác | Xuất 11 hình vào `03_SourceCode/figures/eda_preprocessing/`; kiểm tra đầu ra bằng assert. Bản nháp EDA được giữ để tham khảo |
| 2 | [draft_N3_EDA_T08_T09.ipynb](03_SourceCode/notebooks/draft_N3_EDA_T08_T09.ipynb) | Phân tích tách riêng biến phân loại, ma trận tương quan và tương tác `age`/`bmi` $\times$ `smoker` | Xuất 3 hình T08–T09 |
| 3 | [draft_N3_Modeling_T24_T26.ipynb](03_SourceCode/notebooks/draft_N3_Modeling_T24_T26.ipynb) | Mốc đối chiếu Random Forest, nhóm Boosting (`GB`, `HGB`, `XGBoost`) và biến đổi `log(charges)` | Xuất biểu đồ đối chiếu T24, T26 |
| 4 | [draft_N3_T29_Tuning.ipynb](03_SourceCode/notebooks/draft_N3_T29_Tuning.ipynb) | Tinh chỉnh siêu tham số `RandomizedSearchCV` (5-Fold CV) cho 3 mô hình Boosting | In bảng kết quả CV & `BEST_PARAMS_T29` |
| 5 | [draft_N3_T30_Curves.ipynb](03_SourceCode/notebooks/draft_N3_T30_Curves.ipynb) | Learning Curve và Validation Curve (`max_depth`) chẩn đoán bias–variance | Xuất `learning_curve_comparison.png`, `validation_curve_max_depth.png` |
| 6 | [draft_Feature_Importance.ipynb](03_SourceCode/notebooks/draft_Feature_Importance.ipynb) | Permutation Importance (5-Fold CV & Test holdout), Tree MDI, hệ số `OLS`/`RidgeCV`/`LassoCV`, đối chiếu EDA & Ablation CV | Xuất 6 hình `03_SourceCode/figures/fi_*.png` |
| — | `02_Modeling_Evaluation.ipynb` | Khung tổng hợp modeling chính thức | **Hiện đang trống**, chờ hợp nhất bản cuối từ các notebook nháp |

### Cách 1: Chạy tương tác bằng Jupyter Notebook / JupyterLab

Sau khi kích hoạt môi trường ảo tại thư mục gốc dự án:

```bash
jupyter lab 03_SourceCode/notebooks
# Hoặc dùng giao diện cổ điển:
# jupyter notebook 03_SourceCode/notebooks
```

Trong giao diện Jupyter:
1. Mở notebook theo thứ tự bảng trên.
2. Chọn kernel **`Python (.venv Insurance ML)`** ở góc trên bên phải.
3. Chạy **`Kernel → Restart & Run All`** để đảm bảo mọi biến, bảng và biểu đồ được tái tạo sạch từ đầu.

### Cách 2: Chạy tự động qua dòng lệnh (không cần mở trình duyệt)

Thích hợp khi muốn kiểm tra tái lập toàn bộ notebook và xuất lại biểu đồ từ đầu:

```bash
# Ví dụ chạy trọn vẹn notebook EDA
python -m jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=300 \
  03_SourceCode/notebooks/draft_N3_EDA.ipynb

# Ví dụ chạy trọn vẹn notebook Feature Importance
python -m jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=300 \
  03_SourceCode/notebooks/draft_Feature_Importance.ipynb
```

> **Lưu ý về thư mục làm việc:** Các notebook được thiết kế để đọc `../../data/insurance.csv` khi chạy từ `03_SourceCode/notebooks/` (riêng `draft_N3_EDA.ipynb` và `draft_Feature_Importance.ipynb` tự động nhận diện được cả khi chạy từ thư mục gốc). Khối kiểm tra Google Colab trong các notebook T24–T30 tự động bỏ qua khi chạy cục bộ trên máy cá nhân.

---

## Hướng dẫn sử dụng `predict.py` và kiểm thử

Module [03_SourceCode/predict.py](03_SourceCode/predict.py) cung cấp cả **giao diện dòng lệnh (CLI)** và **hàm Python (`validate_input`, `predict`)** để dự đoán chi phí bảo hiểm cho dữ liệu khách hàng mới.

### 1. Quy ước đầu vào & yêu cầu file mô hình (`.joblib`)

- **Đầu vào bắt buộc đúng 6 cột gốc:** `age`, `sex`, `bmi`, `children`, `smoker`, `region` (không có cột `charges`, không trùng tên cột, không thiếu giá trị):
  - `age`, `children`: số nguyên không âm ($\ge 0$, không nhận boolean).
  - `bmi`: số thực hữu hạn $> 0$.
  - `sex`: `female` hoặc `male`; `smoker`: `yes` hoặc `no`; `region`: `northeast`, `northwest`, `southeast`, `southwest` *(tự động bỏ khoảng trắng đầu/cuối và chuyển chữ thường)*.
- **Yêu cầu artifact mô hình:** vì repository hiện chưa đóng gói sẵn file `.joblib` chính thức, trước khi chạy CLI bạn cần lưu **toàn bộ `Pipeline` đã fit** (gồm tiền xử lý, tạo đặc trưng và estimator; nếu huấn luyện trên `log(charges)` phải bọc bằng `TransformedTargetRegressor`) qua `joblib.dump(fitted_pipeline, "03_SourceCode/models/best_model.joblib")`.
  - Mọi hàm tùy chỉnh dùng trong `FunctionTransformer` phải nằm trong một module `.py` import được (không định nghĩa cục bộ trong `__main__`/notebook) để `joblib.load` hoạt động ở tiến trình mới.
  - Chỉ nạp file `.joblib` từ nguồn đáng tin cậy.

### 2. Chạy dự đoán qua dòng lệnh (CLI)

Chạy từ **thư mục gốc dự án** (thay `path/to/model.joblib` bằng đường dẫn file pipeline đã lưu):

**Dự đoán theo lô từ file CSV (dùng sẵn file mẫu [03_SourceCode/examples/new_customers.csv](03_SourceCode/examples/new_customers.csv)):**
```bash
python 03_SourceCode/predict.py \
  --model path/to/model.joblib \
  --csv 03_SourceCode/examples/new_customers.csv
```

Lưu kết quả ra tệp JSON:
```bash
python 03_SourceCode/predict.py \
  --model path/to/model.joblib \
  --csv 03_SourceCode/examples/new_customers.csv > predictions.json
```

**Dự đoán một khách hàng qua JSON:**

- *Linux / macOS (Bash/Zsh):*
```bash
python 03_SourceCode/predict.py \
  --model path/to/model.joblib \
  --json '{"age":27,"sex":"female","bmi":23.4,"children":1,"smoker":"no","region":"northeast"}'
```

- *Windows (PowerShell):*
```powershell
python 03_SourceCode/predict.py `
  --model path\to\model.joblib `
  --json '{\"age\":27,\"sex\":\"female\",\"bmi\":23.4,\"children\":1,\"smoker\":\"no\",\"region\":\"northeast\"}'
```

**Định dạng đầu ra & mã lỗi:**
- Thành công (`exit code = 0`): `stdout` trả JSON theo đúng thứ tự bản ghi đầu vào:
  ```json
  {"predicted_charges": [6785.56, 41147.13]}
  ```
- Đầu vào hoặc file mô hình không hợp lệ (`exit code = 1`): ghi thông báo `Lỗi: ...` ra `stderr`, `stdout` để trống.

### 3. Gọi trực tiếp từ mã Python

```python
import sys
from pathlib import Path
import joblib

sys.path.append(str(Path("03_SourceCode").resolve()))
from predict import predict

model = joblib.load("path/to/model.joblib")

# Dự đoán 1 khách hàng (dict)
customer = {
    "age": 27,
    "sex": "female",
    "bmi": 23.4,
    "children": 1,
    "smoker": "no",
    "region": "northeast",
}
single_charge = predict(customer, model)[0]
print(f"Chi phí dự đoán: {single_charge:,.2f} USD")

# Dự đoán hàng loạt từ CSV
batch_charges = predict("03_SourceCode/examples/new_customers.csv", model)
print("Dự đoán theo lô (USD):", batch_charges)
```

### 4. Chạy bộ kiểm thử tự động (`test_predict.py`)

Bạn có thể chạy ngay kiểm thử mà **không cần có sẵn file `.joblib` ngoài**, vì [03_SourceCode/test_predict.py](03_SourceCode/test_predict.py) tự huấn luyện một pipeline `GradientBoostingRegressor` thử nghiệm trong thư mục tạm, kiểm tra đầy đủ dự đoán dict/CSV/CLI, chuẩn hóa thứ tự cột & chữ hoa/thường, và các ca đầu vào/đầu ra lỗi:

```bash
python -m unittest discover -s 03_SourceCode -p "test_predict.py" -v
```

Kết quả mong đợi: `Ran 6 tests ... OK`. Xem thêm chi tiết kỹ thuật tại [03_SourceCode/README.md](03_SourceCode/README.md).

---

## Quy trình thực nghiệm & Phát hiện chính

### Nguyên tắc phương pháp luận
1. Loại 1 dòng trùng hoàn toàn trước khi chia dữ liệu (`1.338 → 1.337` dòng).
2. Chia Train/Test 80/20 cố định (`random_state=42`: 1.069 Train / 268 Test); tuyệt đối **không** dùng tập Test cho bước fit tiền xử lý, chọn đặc trưng hay tinh chỉnh siêu tham số.
3. Mọi bước tiền xử lý, tạo đặc trưng tương tác và đánh giá lựa chọn mô hình đều thực hiện trong `Pipeline` với **5-Fold CV** trên tập Train.
4. So sánh trực tiếp target gốc (USD) và biến đổi `log(charges)` qua `TransformedTargetRegressor(func=np.log, inverse_func=np.exp)` trên cùng thước đo USD (RMSE, MAE, $R^2$).

### Tóm tắt kết quả nổi bật từ các notebook thực nghiệm đã chạy
*(Ghi chú: tổng hợp từ [draft_N3_EDA.ipynb](03_SourceCode/notebooks/draft_N3_EDA.ipynb) và [draft_Feature_Importance.ipynb](03_SourceCode/notebooks/draft_Feature_Importance.ipynb) trước khi chốt bản tổng hợp cuối cùng.)*

- **Ba yếu tố chi phối `charges`:**
  - `smoker` đứng **#1 tuyệt đối** trên mọi mô hình và thước đo (median gấp 4,7 lần; Permutation $\Delta\text{RMSE} \approx 10{,}0\text{–}10{,}4\text{k USD}$, chiếm ~64–66% tổng đóng góp).
  - `bmi` yếu nếu đứng riêng (nhóm không hút thuốc $r = 0{,}08$; `LassoCV` ép hệ số chính về `0,0`), nhưng tạo bước nhảy ~20.000 USD tại ngưỡng $\text{BMI} \ge 30$ ở người hút thuốc ($r = 0{,}81$), giúp `bmi` đứng **#2 về $\Delta\text{RMSE}$** ($\approx 3{,}05\text{–}3{,}20\text{k USD}$).
  - `age` tác động cộng tính lên 100% khách hàng (~248–305 USD/năm, hơi cong lên), đứng **#2 về $\Delta\text{MAE}$** ($\approx 2{,}59\text{–}3{,}08\text{k USD}$).
  - `children` có tác động dương nhỏ (+530 đến +740 USD/con sau khi kiểm soát `smoker`/`age`); `sex` và `region` gần như không đóng góp ngoài mẫu (thí nghiệm Ablation 5-Fold CV xác nhận loại bỏ chúng không làm giảm hiệu năng).
- **Hiệu quả của Feature Engineering & `log(charges)` trên 5-Fold Stratified CV (Train):**
  - Thêm tương tác `smoker_bmi`, `obese_smoker`, `age_squared` giúp hồi quy tuyến tính giảm CV RMSE từ **6.155 USD** (`Linear Raw`) xuống **4.467–4.483 USD** (`LassoCV` / `RidgeCV` / `Linear FE`, $R^2 \approx 0{,}85$).
  - Các mô hình Boosting kết hợp `log(charges)` (`HistGradientBoosting`, `GradientBoosting`) đạt **CV MAE thấp nhất (~2.119–2.187 USD)** và tự học được tương tác `smoker × bmi` ngay cả trên 4–6 biến gốc.

---

## Xử lý sự cố thường gặp

| Vấn đề | Nguyên nhân thường gặp | Cách khắc phục |
| --- | --- | --- |
| `ModuleNotFoundError` khi chạy cell trong Jupyter | Jupyter đang chọn kernel Python hệ thống thay vì `.venv` | Chạy `python -m ipykernel install --user --name insurance-ml` trong `.venv` và chọn đúng kernel trong Jupyter |
| `FileNotFoundError: insurance.csv` | Chạy notebook từ thư mục khác `03_SourceCode/notebooks/` | Mở Jupyter tại `03_SourceCode/notebooks` hoặc chạy `nbconvert` đúng đường dẫn như hướng dẫn |
| Lỗi `InconsistentVersionWarning` hoặc lỗi nạp `.joblib` | Phiên bản `scikit-learn`/`numpy`/`joblib` khác lúc lưu mô hình | Tạo môi trường sạch và cài đúng `03_SourceCode/requirements.txt` |
| Lỗi parse `--json` trên Windows PowerShell | PowerShell xử lý dấu ngoặc kép khác Bash | Escape dấu `"` thành `\"` như ví dụ PowerShell ở trên, hoặc dùng tùy chọn `--csv` |
| Lỗi `AttributeError` khi nạp pipeline có `FunctionTransformer` | Hàm FE chỉ định nghĩa trong notebook (`__main__`) | Chuyển hàm FE sang file `.py` import được trước khi `joblib.dump` |

---

## Giới hạn & Trích dẫn dữ liệu

### Giới hạn
Bộ dữ liệu có kích thước nhỏ (1.337 bản ghi sạch) và thiếu thông tin về thời điểm thu thập, bệnh nền, tiền sử điều trị hay tai nạn — vốn là nguyên nhân gây ra phần nhiễu không giải thích được ở nhóm không hút thuốc có chi phí cao. Kết quả từ bộ dữ liệu Mỹ này không tự động đại diện cho chi phí y tế hiện nay hay bối cảnh Việt Nam. Cần phân biệt `charges` (chi phí y tế được bảo hiểm ghi nhận) với phí bảo hiểm phải đóng, tiền tự chi trả hoặc khoản bồi thường.

### Trích dẫn dữ liệu
Khi trích dẫn trong báo cáo hoặc slide, vui lòng ghi rõ nguồn gốc, liên kết và ngày truy cập (xem chi tiết tại [data/README.md](data/README.md)):
- Brett Lantz, *Machine Learning with R*, Packt Publishing — file tải từ [stedy/Machine-Learning-with-R-datasets](https://github.com/stedy/Machine-Learning-with-R-datasets/blob/master/insurance.csv) (đối chiếu khớp với [Kaggle Medical Cost Personal Datasets](https://www.kaggle.com/datasets/mirichoi0218/insurance)).
