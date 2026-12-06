# Hướng dẫn chạy mã nguồn

Thư mục này chứa dữ liệu, hai notebook, ứng dụng Streamlit và hai mô hình đã huấn luyện của đồ án dự đoán chi phí bảo hiểm y tế. [Tổng quan và kết quả đồ án](../README.md)

| Tác vụ | Chương trình | Mô hình được nạp |
|---|---|---|
| Dự đoán một hồ sơ JSON hoặc nhiều hồ sơ từ CSV | [predict.py](predict.py) | `models/best_model.joblib` — pipeline ElasticNet do notebook 02 chọn |
| Nhập hồ sơ trên web và so sánh các kịch bản | [app.py](app.py) | `models/demo_random_forest.joblib` — Random Forest của thí nghiệm T28 |
| Chạy cùng hồ sơ demo từ terminal | [demo_predict.py](demo_predict.py) | Cùng Random Forest và thông số với ứng dụng web |

## Chuẩn bị môi trường

Tạo và kích hoạt `.venv` ở **thư mục gốc**, rồi cài các thư viện theo hướng dẫn cho hệ điều hành của bạn. Lần tái lập ghi trong `reports/` dùng Python 3.13.2 và scikit-learn 1.9.1. [Lệnh cài đặt cho Windows, Linux và macOS](../README.md#chạy-ứng-dụng-streamlit) · [Phiên bản thư viện](requirements.txt)

Chuyển vào thư mục mã nguồn bằng lệnh dưới đây. **Mọi lệnh ở các mục tiếp theo đều chạy trong `03_SourceCode/`** với môi trường vừa tạo đang hoạt động.

```sh
cd 03_SourceCode
```

## Dự đoán bằng ElasticNet

**Nhiều hồ sơ từ CSV.** Mỗi dòng là một hồ sơ, với đúng sáu cột sau. Có thể đổi thứ tự cột. [CSV mẫu](examples/new_customers.csv)

| Cột | Ý nghĩa | Giá trị hợp lệ |
|---|---|---|
| `age` | Tuổi | Số nguyên không âm |
| `sex` | Giới tính | `female`, `male` |
| `bmi` | Chỉ số khối cơ thể (kg/m²) | Số dương hữu hạn |
| `children` | Số con hoặc người phụ thuộc được bảo hiểm | Số nguyên không âm |
| `smoker` | Tình trạng hút thuốc | `yes`, `no` |
| `region` | Vùng cư trú tại Hoa Kỳ | `northeast`, `northwest`, `southeast`, `southwest` |

```sh
python predict.py --model models/best_model.joblib --csv examples/new_customers.csv
```

**Một hồ sơ từ JSON.** Dùng cùng sáu trường với `--json`. Ví dụ cho Bash hoặc Zsh dùng hồ sơ ở dòng đầu của tệp mẫu.

```sh
python predict.py --model models/best_model.joblib --json '{"age":27,"sex":"female","bmi":23.4,"children":1,"smoker":"no","region":"northeast"}'
```

Trong Windows Command Prompt, viết cùng lệnh như sau.

```bat
python predict.py --model models/best_model.joblib --json "{\"age\":27,\"sex\":\"female\",\"bmi\":23.4,\"children\":1,\"smoker\":\"no\",\"region\":\"northeast\"}"
```

CLI trả về một mảng `predicted_charges` theo thứ tự đầu vào, đơn vị USD. Ví dụ JSON trên cho kết quả sau.

```json
{"predicted_charges": [6536.00334433834]}
```

Mỗi trường phải có giá trị. CLI bỏ khoảng trắng ở hai đầu và chuyển giá trị phân loại về chữ thường. Tệp CSV có cột `charges` sẽ bị báo thừa cột vì đây là giá trị cần dự đoán. Khi dữ liệu hoặc mô hình không hợp lệ, chương trình ghi lỗi vào `stderr` và trả mã thoát 1.

Chỉ nạp tệp `joblib` từ nguồn tin cậy. Nếu sao chép pipeline sang một dự án khác, giữ `modeling_common.py` cạnh `predict.py` để Python tìm được hàm tạo đặc trưng khi nạp mô hình. [Mã tạo đặc trưng và tiền xử lý](modeling_common.py)

## Chạy demo Random Forest

```sh
python -m streamlit run app.py
```

Mở địa chỉ hiển thị trong terminal để nhập hồ sơ. Tab **Dự đoán** cho phép thay đổi từng đặc điểm và so sánh chi phí. Tab **Mô hình & dữ liệu** hiển thị hiệu năng và mười đặc trưng quan trọng nhất. Trên Windows, cũng có thể mở ứng dụng bằng cách nhấp đúp [run_demo.cmd](../run_demo.cmd) ở thư mục gốc.

Để tái hiện hồ sơ **Người hút thuốc, BMI cao** từ terminal, dùng lệnh sau.

```sh
python demo_predict.py --age 45 --sex male --bmi 35 --children 2 --smoker yes --region southeast --json
```

Ở CLI demo, `--json` chọn **định dạng đầu ra**. Với mô hình đi kèm, trường `prediction_usd` cho kết quả **43.468,48 USD**. [Video demo](../04_Video_Demo/demo_video.mp4) · [Kịch bản video](demo/demo_script.md) · [Thư viện để dựng lại video](demo/requirements.txt)

Để huấn luyện lại mô hình demo, chạy `python train_model.py`. Lệnh này khớp Random Forest trên toàn bộ 1.337 hồ sơ đã loại trùng và ghi lại `models/demo_random_forest.joblib` cùng `models/model_metadata.json`. Ứng dụng và CLI demo cũng tự thực hiện bước này nếu thiếu tệp mô hình. Các chỉ số đánh giá T28 được lưu kèm mô hình, trong đó RMSE trên tập kiểm tra là 4.311,08 USD. [Pipeline demo](model_utils.py) · [Mã huấn luyện](train_model.py) · [Thông số T28](models/model_metadata.json)

T28 chia ngẫu nhiên 80/20 với seed 42. Có thể xem notebook gốc bằng `git show a09c436:03_SourceCode/notebooks/test.ipynb`. Các mốc nhóm tuổi của demo là 18–24, 25–34, 35–44, 45–54 và từ 55 tuổi.

Để dựng lại video trên Windows, cài `python -m pip install -r demo/requirements.txt` và `python -m playwright install ffmpeg`. Mở ứng dụng ở cổng 8501. Máy cần có Google Chrome cho bước ghi hình. Trong terminal thứ hai, chạy `python demo/record_demo.py`, rồi `python demo/make_video.py` và `python demo/make_storyboard.py`. Lần tạo giọng đọc mới cần kết nối mạng tới Google.

## Tái lập thí nghiệm

Hai notebook đọc trực tiếp [data/insurance.csv](data/insurance.csv) và dùng chung phép chia dữ liệu trong [modeling_common.py](modeling_common.py). Sau khi loại trùng, phép chia phân tầng theo `smoker` với seed 42 tạo 1.069 hồ sơ huấn luyện và 268 hồ sơ kiểm tra.

```sh
python -m ipykernel install --user --name insurance-ml --display-name "Python Insurance ML"
python -m jupyterlab notebooks
```

Trên Windows có thể mở JupyterLab bằng [run_notebooks.cmd](../run_notebooks.cmd). Chọn kernel **Python Insurance ML** rồi chọn **Restart Kernel and Run All Cells** trong notebook cần chạy.

| Notebook | Nội dung và tệp được tạo |
|---|---|
| [01 · Khám phá dữ liệu và tiền xử lý](notebooks/01_EDA_Preprocessing.ipynb) | Khảo sát phân phối chi phí, tương tác giữa các biến và ảnh hưởng của ngoại lai trên tập huấn luyện. Lưu biểu đồ vào [figures/eda_preprocessing](figures/eda_preprocessing/). |
| [02 · Huấn luyện và đánh giá](notebooks/02_Modeling_Evaluation.ipynb) | So sánh, tinh chỉnh và chọn mô hình theo RMSE trung bình của 5 phần đánh giá chéo trên tập huấn luyện. Các ô chạy theo thứ tự tạo tệp trung gian trong `models/stages/`, ghi lại `models/best_model.joblib` và lưu [bảng kết quả](reports/) cùng [biểu đồ đánh giá](figures/modeling/). |

Notebook 02 lưu [hệ số của bốn mô hình tuyến tính](reports/t20_linear_coefficients.csv) ở T20 và [kết quả CV của tám tổ hợp k-NN](reports/t21_knn_distances.csv) ở T21. T30 so sánh ElasticNet và HistGradientBoosting trên cùng năm fold. Có thể đối chiếu [RMSE từng điểm](reports/t30_curves.csv) với [learning curve](figures/modeling/learning_curve.png) và [validation curve](figures/modeling/validation_curve.png).

Để thực thi cả hai notebook từ terminal với kernel trên và lưu đầu ra vào chính các tệp notebook, dùng lệnh sau.

```sh
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=insurance-ml --ExecutePreprocessor.timeout=1800 notebooks/01_EDA_Preprocessing.ipynb notebooks/02_Modeling_Evaluation.ipynb
```

Kết quả đi kèm chọn `ElasticNet_tuned` với RMSE đánh giá chéo **4.598,35 USD**. Trên tập kiểm tra, RMSE là **3.378,88 USD**, MAE là **2.014,25 USD** và R² là **0,9208**. Bản ghi tái lập lưu cả phiên bản môi trường và mã SHA-256 của dữ liệu nguồn. [Kết quả so sánh](reports/t31_t32_model_comparison.csv) · [Bản ghi tái lập](reports/t36_reproducibility.json)

## Kiểm thử dự đoán

```sh
python -m unittest discover -s . -p "test_*.py" -v
```

Bộ kiểm thử bao phủ đầu vào CSV/JSON, số trường từng dòng CSV, đầu ra CLI khi tự huấn luyện, nhóm tuổi trong mô hình đã lưu và kịch bản tăng tuổi trên Streamlit. [Kiểm thử dự đoán](test_predict.py) · [Kiểm thử demo](test_demo.py)

**T42, kiểm tra ngày 06/12/2026 trên Windows.** Nhóm chạy kiểm tra bằng Python 3.13.2 trong venv mới, cài hai tệp phụ thuộc của dự án và demo. `pip check` thành công. Hai notebook chạy từ dữ liệu nguồn với 18 và 19 ô mã; cả 10 kiểm thử đều đạt. Đã kiểm tra dự đoán JSON/CSV, hai tệp khởi động Windows, quay giao diện và dựng lại video. Hai mô hình huấn luyện lại cho dự đoán khớp với mô hình đi kèm trên 1.337 hồ sơ.
