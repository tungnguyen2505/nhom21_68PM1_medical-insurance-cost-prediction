# QUY ƯỚC KỸ THUẬT CHUNG – DỰ ÁN BTL HỌC MÁY (T02)

* **Đề tài:** Medical Insurance Cost Prediction (Dự báo chi phí bảo hiểm y tế cá nhân)
* **Dạng bài toán:** Hồi quy (Regression) – Biến đầu vào $X$ (`age`, `sex`, `bmi`, `children`, `smoker`, `region`), biến mục tiêu $y$ (`charges`).
* **Người lập (T02):** Thành viên 3 | **Phạm vi áp dụng:** Các thành viên trong nhóm.

---

## 1. Quy ước tái lập kết quả (Reproducibility)
* **Hạt giống ngẫu nhiên:** Trong [modeling_common.py](03_SourceCode/modeling_common.py), nhóm dùng hằng số `RANDOM_SEED = 42` ở **tất cả** các bước có yếu tố ngẫu nhiên:
  * Chia dữ liệu (`train_test_split`)
  * Chia tập đánh giá chéo (`KFold`)
  * Tinh chỉnh siêu tham số (`RandomizedSearchCV`)
  * Khởi tạo mô hình (`RandomForestRegressor`, `GradientBoostingRegressor`, v.v.)

---

## 2. Quy tắc chia dữ liệu & Chống rò rỉ dữ liệu (Data Leakage)
*(Vi phạm mục này sẽ bị trừ trực tiếp 1.0 – 2.0 điểm tổng kết)*

1. **Tỷ lệ chia Train / Test:** Chia **80% Train / 20% Test** ngay từ đầu trước khi thực hiện bất kỳ thao tác tính toán thống kê hay biến đổi dữ liệu nào:
   ```python
   from modeling_common import RANDOM_SEED, TEST_SIZE

   X_train, X_test, y_train, y_test = train_test_split(
       X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=X["smoker"]
   )
   ```
   Sau khi loại bỏ một dòng trùng hoàn toàn, phép chia phân tầng theo `smoker` cho 1.069 dòng Train và 268 dòng Test.
2. **Đóng gói Pipeline bắt buộc:** Mọi bước xử lý có học tham số từ dữ liệu (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `PolynomialFeatures`...) **bắt buộc** phải nằm trong `ColumnTransformer` và `Pipeline` của Scikit-learn. Tuyệt đối không gọi `.fit()` hoặc `.fit_transform()` trên toàn bộ tập dữ liệu gốc.
3. **Quy trình Cross-Validation:** Sử dụng `KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)` với `N_SPLITS = 5`, chỉ chạy trên tập **Train** (`X_train, y_train`). `GridSearchCV` / `RandomizedSearchCV` phải bọc bên ngoài toàn bộ `Pipeline`.
4. **Bảo vệ tập Test:** Tập `X_test, y_test` chỉ được mở khóa và dùng **01 lần duy nhất** ở bước đánh giá cuối cùng (T31). Tuyệt đối không tinh chỉnh lại mô hình hay tham số sau khi đã xem kết quả trên tập Test.

---

## 3. Bộ chỉ số đánh giá & So sánh mô hình
* **Chỉ số định lượng bắt buộc:** Mọi mô hình của nhóm phải xuất đủ 3 chỉ số trên cả tập Validation (CV `mean ± std`) và tập Test:
  1. **RMSE** (Root Mean Squared Error) – chỉ số chính để tối ưu và so sánh.
  2. **MAE** (Mean Absolute Error) – đánh giá sai số tuyệt đối trung bình, ít nhạy cảm với ngoại lai.
  3. **$R^2$** (Coefficient of Determination) – mức độ giải thích phương sai của mô hình.
  *(Có thể bổ sung thêm RMSLE hoặc MAPE để phân tích sâu hơn).*
* **Quy tắc biến đổi mục tiêu (`log(charges)`):** Khi dùng `TransformedTargetRegressor` với hàm biến đổi $\log$, kết quả dự đoán **bắt buộc** phải được biến đổi ngược về thang gốc (USD) trước khi tính RMSE/MAE/$R^2$ để đảm bảo so sánh công bằng với các mô hình không dùng $\log$.
* **Biểu đồ đánh giá:** Vì đây là bài toán hồi quy, nhóm sử dụng **Residual Plot** (biểu đồ phần dư) và **Predicted vs. Actual**, không dùng Confusion Matrix hay ROC-AUC.

---

## 4. Quy chuẩn viết Code & Đường dẫn
* **Chuẩn định dạng:** Tuân thủ **PEP8** (thụt lề 4 dấu cách, độ dài dòng hợp lý, import thư viện gọn gàng ở đầu file).
* **Quy tắc đặt tên:**
  * Biến, hàm, tên cột dữ liệu mới: dùng `snake_case` (ví dụ: `bmi_category`, `age_group`, `smoker_bmi`, `obese_smoker`, `age_squared`).
  * Hằng số cấu hình: dùng `UPPER_SNAKE_CASE` (ví dụ: `RANDOM_SEED = 42`, `TEST_SIZE = 0.2`).
* **Đường dẫn tương đối:** Mọi notebook nằm trong `03_SourceCode/notebooks/` phải dùng đường dẫn tương đối (ví dụ: `../../data/insurance.csv`, `../models/best_model.joblib`). Tuyệt đối không để đường dẫn tuyệt đối của máy cá nhân hay Google Drive (`/content/drive/...`) trong file nộp chính thức.
* **Chú thích:** Mỗi khối biểu đồ hoặc mô hình trong Notebook phải đi kèm cell Markdown giải thích ngắn gọn lý do thực hiện và nhận xét rút ra từ kết quả.

---

## 5. Quy tắc GitHub & Phối hợp làm việc nhóm
1. **Phân nhánh (Branching):**
   * Nhánh `main` chỉ chứa code đã hoàn thiện và chạy thông suốt từ đầu đến cuối.
   * Mỗi thành viên làm việc trên nhánh riêng theo quy tắc: `feat/nguoi1-<ten-viec>`, `feat/nguoi2-<ten-viec>`, `feat/nguoi3-<ten-viec>`. Không push trực tiếp đè lên `main`.
2. **Quy ước Commit Message:** Viết ngắn gọn theo cấu trúc `<loại>: <nội dung>`:
   * `feat:` thêm tính năng, biểu đồ, mô hình mới (ví dụ: `feat: them bieu do tuong tac smoker va bmi`).
   * `fix:` sửa lỗi code hoặc đường dẫn.
   * `docs:` cập nhật báo cáo, README, ghi chú.
3. **Tránh xung đột file Notebook (`.ipynb`):** Khi làm trên Google Colab hoặc máy cá nhân, mỗi người code trên file nháp riêng (ví dụ `draft_N3_EDA.ipynb`), sau đó bàn giao cho người phụ trách chính ghép vào 2 file nộp chuẩn (`01_EDA_Preprocessing.ipynb` của Người 1 và `02_Modeling_Evaluation.ipynb` của Người 2).
4. **Môi trường & `requirements.txt`:** Không xuất file `requirements.txt` trực tiếp từ Google Colab. Người 1 chịu trách nhiệm xuất `requirements.txt` từ môi trường ảo (`venv`) sạch trên máy tính cá nhân.

---

## 6. Cấu trúc thư mục và tên tệp
Các đường dẫn sau được tính từ thư mục gốc của project.

```text
.
├── T02_Technical_Conventions.md
├── README.md
├── data/
│   ├── insurance.csv
│   └── README.md
├── 01_Report/
│   ├── Chuong_1_Gioi_thieu_bai_toan_va_muc_tieu.docx
│   └── Chuong_4_Ket_qua_thuc_nghiem_va_danh_gia.docx
└── 03_SourceCode/
    ├── notebooks/
    │   ├── 01_EDA_Preprocessing.ipynb
    │   ├── T11_T15_Data_Baseline.ipynb
    │   ├── T25_Model_Selection_CV.ipynb
    │   ├── T31_T32_Test_Comparison.ipynb
    │   ├── 02_Modeling_Evaluation.ipynb
    │   ├── draft_N3_T33_ErrorAnalysis.ipynb
    │   └── draft_Feature_Importance.ipynb
    ├── reports/                            # Bảng kết quả CV, tinh chỉnh, Test và tái lập
    ├── figures/                            # Biểu đồ EDA và đánh giá mô hình
    ├── models/
    │   ├── stages/                         # Dữ liệu và mô hình trung gian
    │   └── best_model.joblib
    ├── examples/new_customers.csv
    ├── modeling_common.py
    ├── predict.py
    ├── test_predict.py
    ├── requirements.txt
    └── README.md
```

### Quy cách gói nộp cuối kỳ

Trong thư mục nộp `[Ten_Nhom]_[Ma_Lop]_Medical_Insurance_Cost_Prediction/`, đặt báo cáo PDF ở `01_Report/Bao_cao_BTL_[Ten_Nhom].pdf` (15–25 trang A4, Times New Roman 13, giãn dòng 1,3–1,5) và slide PDF ở `02_Slide/Slide_Thuyet_trinh_[Ten_Nhom].pdf` (12–15 trang). Rubric quy định phần dữ liệu ở `03_SourceCode/data/` gồm dữ liệu gốc hoặc mô tả cách tải và nguồn. Trong project đang làm việc, dữ liệu gốc ở [data/insurance.csv](data/insurance.csv) và thông tin nguồn ở [data/README.md](data/README.md). Video demo dự phòng dài 3 phút, nếu có, đặt ở `04_Video_Demo/`.
