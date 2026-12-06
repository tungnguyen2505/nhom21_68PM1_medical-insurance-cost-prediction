# Hướng dẫn chạy mã nguồn dự đoán chi phí bảo hiểm

Dự án ước tính `charges` (USD) từ sáu thông tin của một hồ sơ bảo hiểm. Kho mã nguồn có sẵn dữ liệu và hai mô hình đã huấn luyện.

| Mục đích | Mô hình có sẵn | Cách chạy |
|---|---|---|
| Dự đoán cho một hồ sơ JSON hoặc nhiều hồ sơ trong CSV | `models/best_model.joblib`, pipeline ElasticNet do notebook 02 chọn | [predict.py](predict.py) |
| Nhập hồ sơ, xem dự đoán và so sánh các kịch bản | `models/demo_random_forest.joblib`, Random Forest T28 | [Ứng dụng Streamlit](app.py) hoặc [CLI demo](demo_predict.py) |

## Cài đặt môi trường

Chạy tất cả lệnh bên dưới từ **thư mục gốc của dự án**, nơi có `03_SourceCode/` và `run_demo.cmd`. Tệp [requirements.txt](requirements.txt) ghim phiên bản thư viện và tự chọn bản SciPy theo hệ điều hành.

**Windows** — lần chạy kiểm chứng dùng Python 3.13.2. Mở Command Prompt (CMD) và chạy các lệnh sau.

```bat
py -3.13 -m venv .venv
.venv\Scripts\activate.bat
python -X utf8 -m pip install -r 03_SourceCode\requirements.txt
```

**Linux / macOS** — lần chạy trước trên Linux dùng Python 3.14.10.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r 03_SourceCode/requirements.txt
```

## Chạy demo Random Forest

Trên Windows, sau khi cài môi trường, nhấp đúp [run_demo.cmd](../run_demo.cmd). Trên mọi nền tảng, có thể mở ứng dụng từ terminal đã kích hoạt `.venv` bằng lệnh sau.

```sh
python -m streamlit run 03_SourceCode/app.py
```

Mở địa chỉ Streamlit hiển thị trong terminal, chọn hồ sơ mẫu hoặc nhập thông tin rồi nhấn **Dự đoán chi phí**. Phần **Phân tích nhanh** cho biết dự đoán thay đổi bao nhiêu khi thay đổi riêng tình trạng hút thuốc, BMI hoặc tuổi.

Để dự đoán bằng cùng mô hình trên dòng lệnh, truyền các trường cần thay đổi. Những trường còn lại dùng giá trị mặc định. Cờ `--json` xuất kết quả với chi phí dự đoán ở trường `prediction_usd`.

```sh
python 03_SourceCode/demo_predict.py --age 45 --bmi 35 --smoker yes --json
```

Nếu thiếu `demo_random_forest.joblib`, cả hai chương trình demo đều gọi [train_model.py](train_model.py) để huấn luyện Random Forest trên toàn bộ 1.337 hồ sơ đã loại trùng và ghi lại mô hình cùng `models/model_metadata.json`. Pipeline demo nằm trong [model_utils.py](model_utils.py). Các chỉ số hiển thị trên giao diện lấy từ lần đánh giá T28. [Thông số mô hình demo](models/model_metadata.json) · [Video demo](demo/demo_video.mp4) · [Kịch bản](demo/demo_script.md)

Nếu cần quay và dựng lại video, cài thêm các thư viện trong [demo/requirements.txt](demo/requirements.txt).

## Dự đoán bằng mô hình của notebook 02

Để dự đoán cho hai hồ sơ trong [CSV mẫu](examples/new_customers.csv), chạy lệnh sau.

```sh
python 03_SourceCode/predict.py --model 03_SourceCode/models/best_model.joblib --csv 03_SourceCode/examples/new_customers.csv
```

Để dự đoán cho một người, dùng `--json` và truyền một đối tượng có đủ sáu trường. Ví dụ trong **Windows CMD** dùng dấu `\` để giữ các dấu nháy kép bên trong JSON.

```bat
python 03_SourceCode/predict.py --model 03_SourceCode/models/best_model.joblib --json "{\"age\":27,\"sex\":\"female\",\"bmi\":23.4,\"children\":1,\"smoker\":\"no\",\"region\":\"northeast\"}"
```

Trong **Bash**, đặt đối tượng JSON trong dấu nháy đơn.

```bash
python 03_SourceCode/predict.py --model 03_SourceCode/models/best_model.joblib --json '{"age":27,"sex":"female","bmi":23.4,"children":1,"smoker":"no","region":"northeast"}'
```

| Trường | Giá trị được `predict.py` chấp nhận |
|---|---|
| `age`, `children` | Số nguyên không âm |
| `bmi` | Số dương hữu hạn |
| `sex` | `female`, `male` |
| `smoker` | `yes`, `no` |
| `region` | `northeast`, `northwest`, `southeast`, `southwest` |

Mỗi hồ sơ phải có đúng sáu trường trên và đủ giá trị. CLI chấp nhận các cột theo thứ tự bất kỳ, bỏ khoảng trắng ở hai đầu và chuyển các giá trị phân loại về chữ thường. Đầu ra là JSON với mảng `predicted_charges`, mỗi phần tử là chi phí USD theo thứ tự hồ sơ. Khi dữ liệu hoặc tệp mô hình không hợp lệ, CLI ghi lỗi vào `stderr` và trả mã thoát 1.

Chỉ nạp tệp `joblib` từ nguồn tin cậy. Giữ [modeling_common.py](modeling_common.py) cạnh `predict.py` để Python tìm được hàm tạo đặc trưng khi nạp pipeline.

## Chạy lại thí nghiệm

Hai notebook cùng đọc [data/insurance.csv](data/insurance.csv) và dùng [modeling_common.py](modeling_common.py) để tạo đặc trưng và tiền xử lý. Trong môi trường đã kích hoạt, đăng ký kernel của dự án rồi mở JupyterLab.

```sh
python -m ipykernel install --user --name insurance-ml --display-name "Python Insurance ML"
python -m jupyterlab 03_SourceCode/notebooks
```

Trên Windows, [run_notebooks.cmd](../run_notebooks.cmd) cũng mở JupyterLab bằng Python trong `.venv`. Chọn kernel **Python Insurance ML** rồi dùng **Restart Kernel and Run All Cells**.

1. [01_EDA_Preprocessing.ipynb](notebooks/01_EDA_Preprocessing.ipynb) dùng cùng hàm chia dữ liệu với notebook 02. Phân phối chi phí, tương tác giữa các đặc trưng và thí nghiệm ngoại lai được khảo sát trên 1.069 hồ sơ huấn luyện. Notebook minh họa pipeline tiền xử lý và lưu biểu đồ vào [figures/eda_preprocessing/](figures/eda_preprocessing/).
2. [02_Modeling_Evaluation.ipynb](notebooks/02_Modeling_Evaluation.ipynb) tự đọc dữ liệu gốc, loại trùng rồi chia 1.069 hồ sơ huấn luyện và 268 hồ sơ kiểm tra, phân tầng theo `smoker` với seed 42. Notebook tinh chỉnh và chọn mô hình có RMSE trung bình thấp nhất qua đánh giá chéo 5 phần trên tập huấn luyện. Chạy các ô từ đầu để tạo dữ liệu trung gian trong `models/stages/`, cập nhật `models/best_model.joblib` và ghi kết quả vào [reports/](reports/) cùng [figures/modeling/](figures/modeling/).

Để chạy cả hai notebook từ terminal và lưu kết quả vào chính các tệp notebook, chạy lệnh dưới đây với kernel đã đăng ký.

```sh
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=insurance-ml --ExecutePreprocessor.timeout=1800 03_SourceCode/notebooks/01_EDA_Preprocessing.ipynb 03_SourceCode/notebooks/02_Modeling_Evaluation.ipynb
```

Trong kết quả đi kèm kho mã nguồn, `ElasticNet_tuned` có RMSE trung bình khi đánh giá chéo là **4.598,35 USD**. Trên 268 hồ sơ kiểm tra, mô hình đạt RMSE **3.378,88 USD**, MAE **2.014,25 USD** và R² **0,9208**. [Bảng so sánh các mô hình](reports/t31_t32_model_comparison.csv) · [Cấu hình và kết quả tái lập](reports/t36_reproducibility.json)

## Kiểm thử dự đoán

```sh
python -m unittest discover -s 03_SourceCode -p "test_predict.py" -v
```

Sáu ca kiểm thử trong [test_predict.py](test_predict.py) dùng một pipeline tạm để kiểm tra hàm dự đoán và CLI, gồm đầu vào dict/CSV/JSON, chuẩn hóa và sắp xếp cột, xử lý lỗi và kiểm tra đầu ra mô hình.
