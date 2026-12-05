# Dự đoán chi phí bảo hiểm y tế cá nhân

Đồ án Học máy *Medical Insurance Cost Prediction* ước tính chi phí y tế cá nhân do bảo hiểm ghi nhận (`charges`, USD) từ sáu thông tin trong hồ sơ. Dự án gồm một thí nghiệm so sánh các mô hình hồi quy và một ứng dụng Streamlit cho phép thay đổi hồ sơ để xem dự đoán thay đổi bao nhiêu.

| Mục đích | Mô hình | Cách sử dụng |
|---|---|---|
| Dự đoán cho hồ sơ mới bằng mô hình được chọn qua đánh giá chéo | ElasticNet đã tinh chỉnh (`best_model.joblib`) | [CLI nhận CSV hoặc JSON](03_SourceCode/predict.py) |
| Khám phá từng hồ sơ và so sánh các kịch bản trên giao diện | Random Forest T28 (`demo_random_forest.joblib`) | [Ứng dụng Streamlit](03_SourceCode/app.py) · [Video demo](03_SourceCode/demo/demo_video.mp4) |

## Chạy demo

Dữ liệu và cả hai mô hình đã huấn luyện đều có sẵn trong kho. Chạy các lệnh sau từ thư mục gốc của dự án.

**Windows** — mở Command Prompt (CMD) với Python 3.12 đã cài đặt.

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r 03_SourceCode\requirements.txt
run_demo.cmd
```

**Linux / macOS** — môi trường ghi nhận kết quả thực nghiệm dùng Python 3.14.10.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r 03_SourceCode/requirements.txt
python -m streamlit run 03_SourceCode/app.py
```

Mở địa chỉ Streamlit hiển thị trong terminal, chọn hồ sơ mẫu rồi nhấn **Dự đoán chi phí**. Phần *Phân tích nhanh* giữ các thông tin khác cố định và lần lượt thay đổi tình trạng hút thuốc, BMI hoặc tuổi. Các chỉ số trên giao diện thuộc thí nghiệm Random Forest T28. [Thông số mô hình demo](03_SourceCode/models/model_metadata.json)

![Giao diện Streamlit so sánh chi phí dự đoán khi thay đổi từng đặc điểm của một hồ sơ](03_SourceCode/demo/screenshots/04_whatif.png)

## Dự đoán từ tệp CSV

Trong terminal đã kích hoạt `.venv`, chạy lệnh sau để dự đoán cho hai hồ sơ mẫu bằng ElasticNet.

```sh
python 03_SourceCode/predict.py --model 03_SourceCode/models/best_model.joblib --csv 03_SourceCode/examples/new_customers.csv
```

Để dùng dữ liệu riêng, thay đường dẫn sau `--csv` bằng tệp có đúng sáu cột dưới đây. Mỗi dòng là một hồ sơ và cần có đủ sáu giá trị. [Tệp CSV mẫu](03_SourceCode/examples/new_customers.csv)

| Cột | Giá trị đầu vào |
|---|---|
| `age` | Tuổi, số nguyên không âm |
| `sex` | `female`, `male` |
| `bmi` | Chỉ số khối cơ thể (kg/m²), số dương hữu hạn |
| `children` | Số con hoặc người phụ thuộc được bảo hiểm, số nguyên không âm |
| `smoker` | Tình trạng hút thuốc, `yes` hoặc `no` |
| `region` | Khu vực tại Hoa Kỳ, gồm `northeast`, `northwest`, `southeast`, `southwest` |

CLI trả về JSON với trường `predicted_charges` chứa một giá trị USD cho mỗi dòng, theo thứ tự trong tệp. Với một hồ sơ đơn lẻ, dùng `--json` và truyền một đối tượng có cùng sáu trường. [Ví dụ JSON và hướng dẫn kỹ thuật](03_SourceCode/README.md)

## Dữ liệu và kết quả thực nghiệm

Bộ dữ liệu gồm 1.338 hồ sơ tại Hoa Kỳ. Sau khi loại một dòng trùng hoàn toàn, nhóm chia 1.337 hồ sơ thành **1.069 mẫu huấn luyện** và **268 mẫu kiểm tra**, phân tầng theo `smoker` với seed 42. Các bước tiền xử lý được khớp trên phần huấn luyện của từng lượt đánh giá chéo. [Nguồn và mô tả dữ liệu](03_SourceCode/data/README.md) · [Mã tiền xử lý](03_SourceCode/modeling_common.py)

Notebook chọn **ElasticNet** vì mô hình đạt RMSE trung bình thấp nhất qua 5 lượt đánh giá chéo trên tập huấn luyện. Bảng dưới trích kết quả của mô hình được chọn và mô hình cơ sở luôn dự đoán chi phí trung bình của tập huấn luyện.

| Mô hình | RMSE trung bình khi đánh giá chéo (USD) | RMSE trên tập kiểm tra (USD) | MAE trên tập kiểm tra (USD) | R² trên tập kiểm tra |
|---|---:|---:|---:|---:|
| Dự đoán bằng trung bình (`Dummy_mean`) | 12.098,18 | 12.012,59 | 9.080,77 | −0,0010 |
| **ElasticNet đã tinh chỉnh** | **4.598,35** | **3.378,88** | **2.014,25** | **0,9208** |

Trên 268 hồ sơ kiểm tra, dự đoán của ElasticNet lệch trung bình **2.014,25 USD** theo trị tuyệt đối. Bước khám phá dữ liệu đã khảo sát toàn bộ tập trước khi đánh giá. Khả năng áp dụng cho hồ sơ tại Việt Nam cần được kiểm chứng bằng dữ liệu địa phương. [Bảng so sánh đầy đủ](03_SourceCode/reports/t31_t32_model_comparison.csv) · [Cấu hình và kết quả tái lập](03_SourceCode/reports/t36_reproducibility.json)

## Chạy lại thí nghiệm và kiểm thử

Từ thư mục gốc, dùng môi trường `.venv` đã kích hoạt để mở JupyterLab. Trên Windows, có thể mở bằng `run_notebooks.cmd`.

```sh
python -m jupyterlab 03_SourceCode/notebooks
```

Chọn kernel của môi trường vừa cài và dùng **Restart Kernel and Run All Cells** trong notebook cần chạy. Cả hai notebook đều đọc trực tiếp `data/insurance.csv` trong thư mục mã nguồn.

1. [01 · Khám phá và tiền xử lý](03_SourceCode/notebooks/01_EDA_Preprocessing.ipynb) khảo sát phân phối chi phí, ngoại lai và mối liên hệ giữa các biến. Biểu đồ được lưu trong [figures/eda_preprocessing](03_SourceCode/figures/eda_preprocessing/).
2. [02 · Huấn luyện và đánh giá](03_SourceCode/notebooks/02_Modeling_Evaluation.ipynb) so sánh các mô hình, tinh chỉnh siêu tham số và phân tích sai số. Chạy toàn bộ notebook sẽ tạo lại `models/best_model.joblib`, [các bảng kết quả](03_SourceCode/reports/) và [biểu đồ đánh giá](03_SourceCode/figures/modeling/).

Chạy bộ kiểm thử đầu vào, đầu ra và giao diện dòng lệnh của `predict.py` bằng lệnh sau.

```sh
python -m unittest discover -s 03_SourceCode -p "test_predict.py" -v
```

## Tài liệu đi kèm

| Tài liệu | Nội dung hiện có |
|---|---|
| [Báo cáo kỹ thuật](01_Report/) | Năm chương định dạng Word, từ giới thiệu bài toán đến kết luận và hướng phát triển |
| [Slide thuyết trình](02_Slide/) | Bản PowerPoint *Báo cáo Tiến độ 01 – Medical Insurance Cost Prediction* |
| [Video minh họa](03_SourceCode/demo/demo_video.mp4) | Bản ghi ứng dụng Streamlit dùng Random Forest, kèm [kịch bản demo](03_SourceCode/demo/demo_script.md) |
