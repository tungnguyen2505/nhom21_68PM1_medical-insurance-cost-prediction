# Dự đoán chi phí bảo hiểm y tế cá nhân

Đồ án Học máy của **Nhóm 21** ước tính chi phí y tế do bảo hiểm ghi nhận cho một cá nhân tại Hoa Kỳ (`charges`, USD). Mô hình dùng sáu thông tin trong hồ sơ gồm tuổi, giới tính, BMI, số người phụ thuộc, tình trạng hút thuốc và vùng cư trú.

[Báo cáo đồ án (Word)](01_Report/Bao_cao_BTL_Nhom21_Bien_tap.docx) · [Slide thuyết trình (PDF)](02_Slide/Slide_Thuyet_trinh_Nhom21.pdf) · [Video demo (3 phút)](03_SourceCode/demo/demo_video.mp4) · [Hướng dẫn mã nguồn](03_SourceCode/README.md)

## Kết quả thực nghiệm

Từ 1.338 hồ sơ ban đầu, nhóm loại một dòng trùng và chia dữ liệu theo tỷ lệ 80/20, phân tầng theo tình trạng hút thuốc với seed 42. Nhóm so sánh 21 cấu hình bằng đánh giá chéo 5 phần trên **1.069 hồ sơ huấn luyện**. ElasticNet sau tinh chỉnh có RMSE trung bình thấp nhất theo tiêu chí này. **268 hồ sơ kiểm tra** được giữ riêng để đánh giá sau khi chọn mô hình. [Nguồn dữ liệu](03_SourceCode/data/README.md) · [Thông số tái lập](03_SourceCode/reports/t36_reproducibility.json)

| Mô hình | RMSE trung bình khi đánh giá chéo (USD) | RMSE kiểm tra (USD) | MAE kiểm tra (USD) | R² kiểm tra |
|---|---:|---:|---:|---:|
| Dự đoán bằng chi phí trung bình của tập huấn luyện | 12.098,18 | 12.012,59 | 9.080,77 | −0,0010 |
| **ElasticNet sau tinh chỉnh** | **4.598,35** | **3.378,88** | **2.014,25** | **0,9208** |

Trên tập kiểm tra, dự đoán của ElasticNet lệch trung bình khoảng **2.014 USD mỗi hồ sơ** theo trị tuyệt đối. Nhóm cũng thống kê sai số theo tình trạng hút thuốc và ngưỡng BMI 30 để đánh giá mức chênh lệch giữa các nhóm. [So sánh đủ 21 cấu hình](03_SourceCode/reports/t31_t32_model_comparison.csv) · [Sai số theo nhóm](03_SourceCode/reports/error_by_segment.csv)

## Chạy ứng dụng Streamlit

Ứng dụng và video dùng **Random Forest** từ thí nghiệm T28. Mô hình demo đã được huấn luyện trên toàn bộ 1.337 hồ sơ sau khi loại trùng. Các chỉ số trên giao diện lấy từ lần đánh giá T28. Cả mô hình demo và pipeline ElasticNet đều có sẵn trong kho. [Thông số Random Forest](03_SourceCode/models/model_metadata.json)

Chạy các lệnh sau từ **thư mục gốc** của dự án.

**Windows · Command Prompt** (Python 3.13, bản ghi tái lập dùng 3.13.2)

```bat
py -3.13 -m venv .venv
.venv\Scripts\activate.bat
set "PYTHONUTF8=1"
python -m pip install -r 03_SourceCode\requirements.txt
run_demo.cmd
```

**Linux / macOS · Bash hoặc Zsh** (Python 3.14 theo tệp phụ thuộc)

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r 03_SourceCode/requirements.txt
python -m streamlit run 03_SourceCode/app.py
```

Mở địa chỉ Streamlit hiển thị trong terminal. Chọn hồ sơ **Người hút thuốc, BMI cao** rồi bấm **Dự đoán chi phí**. Với hồ sơ này, khi chỉ đổi tình trạng hút thuốc sang “không”, dự đoán giảm từ **43.468 USD** xuống **9.528 USD**. Phần **Phân tích nhanh** còn cho phép so sánh với hai kịch bản đưa BMI về 25 hoặc tăng tuổi thêm 5 năm.

![Giao diện Streamlit so sánh chi phí dự đoán của hồ sơ hiện tại với ba kịch bản thay đổi hút thuốc, BMI và tuổi](03_SourceCode/demo/screenshots/04_whatif.png)

## Dự đoán từ CSV bằng ElasticNet

Trong terminal đã kích hoạt môi trường, chạy lệnh sau từ thư mục gốc để dự đoán cho hai hồ sơ mẫu.

```sh
python 03_SourceCode/predict.py --model 03_SourceCode/models/best_model.joblib --csv 03_SourceCode/examples/new_customers.csv
```

Trường JSON `predicted_charges` trả về chi phí theo đúng thứ tự các dòng, khoảng **6.536,00 USD** và **41.104,05 USD** với tệp mẫu. [CSV mẫu](03_SourceCode/examples/new_customers.csv) · [Định dạng đầu vào và ví dụ JSON](03_SourceCode/README.md#dự-đoán-bằng-elasticnet)

## Khám phá thí nghiệm

| Nội dung | Tài liệu trong kho |
|---|---|
| Phân phối chi phí, tương tác giữa BMI và hút thuốc, xử lý ngoại lai | [Notebook 01](03_SourceCode/notebooks/01_EDA_Preprocessing.ipynb) · [Biểu đồ khám phá dữ liệu](03_SourceCode/figures/eda_preprocessing/) |
| Tạo đặc trưng, tinh chỉnh, chọn mô hình và phân tích sai số | [Notebook 02](03_SourceCode/notebooks/02_Modeling_Evaluation.ipynb) · [Biểu đồ đánh giá](03_SourceCode/figures/modeling/) |
| Cài đặt, chạy lại notebook và kiểm thử CLI | [Hướng dẫn kỹ thuật](03_SourceCode/README.md) · [Quy ước thực nghiệm](T02_Technical_Conventions.md) |

Dữ liệu mô tả các hồ sơ tại Hoa Kỳ. Việc áp dụng kết quả cho thị trường bảo hiểm Việt Nam cần được kiểm chứng bằng dữ liệu địa phương.
