# Hướng dẫn chạy mã nguồn

## Môi trường Windows

Môi trường tại gốc dự án: `.venv` (Python 3.12.10). Thư mục `03_SourceCode/venv` cũ là môi trường Linux, không dùng để chạy trên Windows.

- Nhấp đúp `run_demo.cmd` tại gốc dự án để mở Streamlit.
- Nhấp đúp `run_notebooks.cmd` để mở JupyterLab, chọn kernel **Python Insurance ML (.venv)**.
- Trong IDE, chọn interpreter `.venv\Scripts\python.exe`.

Cài lại từ PowerShell tại gốc dự án (máy đã có `uv`):

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r 03_SourceCode/requirements.txt
.venv/Scripts/python.exe -m ipykernel install --user --name insurance-ml --display-name "Python Insurance ML (.venv)"
```

Requirements dùng SciPy 1.16.3 trên Windows vì bản 1.18.1 bị treo khi nạp thư viện trong lần kiểm tra trên máy này. Các file chạy nhanh giới hạn số luồng BLAS/OpenMP và bật UTF-8 cho đầu ra tiếng Việt.

Đã xác nhận trên môi trường này (03/12/2026): 6/6 test dự đoán đạt, CLI nạp được `best_model.joblib`, Streamlit AppTest mở giao diện và bấm dự đoán thành công, các thư viện notebook nạp được và `uv pip check` không báo xung đột. Chưa chạy lại toàn bộ hai notebook trong lần cài môi trường này.

## Luồng chính

Chỉ cần hai notebook trong `notebooks/`: **01 → 02**. Notebook 02 hợp nhất toàn bộ các bước trước đây nằm trong T11–T15, T25, T31–T32, T33, T34 và T36–T37. Các bản nháp cũ đã được dọn gọn (vẫn lưu trong lịch sử Git).

| Thành phần | Vai trò |
|---|---|
| `data/insurance.csv` | Dữ liệu gốc duy nhất, không chỉnh sửa khi chạy |
| `modeling_common.py` | Cấu hình seed/CV, đọc dữ liệu, tạo đặc trưng, Pipeline/ColumnTransformer |
| `notebooks/01_EDA_Preprocessing.ipynb` | EDA và minh họa pipeline tiền xử lý chung |
| `notebooks/02_Modeling_Evaluation.ipynb` | Huấn luyện đến đánh giá, đóng gói và phân tích kết quả |
| `models/best_model.joblib` | Pipeline nhận sáu cột gốc, trả chi phí USD |
| `reports/` | Kết quả CV/tuning/test, tái lập và phân tích lỗi/importance |
| `figures/eda_preprocessing/`, `figures/modeling/` | Hình chính thức cho báo cáo |
| `examples/new_customers.csv` | Hai bản ghi để demo |
| `test_predict.py` | Kiểm thử API/CLI bằng pipeline tạm |

Các artifact cũ có tiền tố `t15`, `t25`, `t31_t32`, `t36` được giữ tên để đối chiếu nhiệm vụ và tránh phá liên kết. Đây là **tên kết quả**, không phải các notebook cần chạy thêm.

## Môi trường và thực thi

Từ gốc dự án, kích hoạt môi trường Python, cài `python -m pip install -r 03_SourceCode/requirements.txt`, rồi đăng ký kernel bằng `python -m ipykernel install --user --name insurance-ml --display-name "Python Insurance ML"`. Yêu cầu phiên bản cụ thể nằm trong [requirements.txt](requirements.txt).

```bash
jupyter lab 03_SourceCode/notebooks
```

Chọn kernel `Python Insurance ML`, chạy Restart Kernel and Run All Cells. Để chạy tự động từ gốc dự án:

```bash
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=insurance-ml \
  --ExecutePreprocessor.timeout=1800 \
  03_SourceCode/notebooks/01_EDA_Preprocessing.ipynb

jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=insurance-ml \
  --ExecutePreprocessor.timeout=1800 \
  03_SourceCode/notebooks/02_Modeling_Evaluation.ipynb
```

Thời gian chạy phụ thuộc máy; notebook 02 thực hiện nhiều lượt CV. Với máy nhiều lõi, có thể đặt `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` trước lệnh chạy để tránh quá nhiều luồng BLAS/OpenMP cho dữ liệu nhỏ.

Notebook 02 tự tạo mọi artifact cần dùng; không yêu cầu tải mô hình trung gian từ bản nháp. Sau khi chạy, dùng bảng `reports/t31_t32_model_comparison.csv` và metadata `reports/t36_reproducibility.json` làm nguồn số liệu chính thức, thay vì trộn kết quả từ các bản thử nghiệm khác phép chia.

## Dự đoán dữ liệu mới

Chạy từ gốc dự án:

```bash
python 03_SourceCode/predict.py \
  --model 03_SourceCode/models/best_model.joblib \
  --csv 03_SourceCode/examples/new_customers.csv

python 03_SourceCode/predict.py \
  --model 03_SourceCode/models/best_model.joblib \
  --json '{"age":27,"sex":"female","bmi":23.4,"children":1,"smoker":"no","region":"northeast"}'
```

Đầu vào phải chứa đúng sáu cột `age,sex,bmi,children,smoker,region`, không có `charges` hoặc giá trị thiếu. `age` và `children` là số nguyên không âm; BMI là số hữu hạn dương; `sex` nhận female/male, `smoker` nhận yes/no, `region` nhận northeast/northwest/southeast/southwest. Chuỗi phân loại được bỏ khoảng trắng và chuyển chữ thường. Hàm không tự huấn luyện mô hình hoặc tự điền giá trị thiếu của yêu cầu CLI.

Đầu ra là JSON `{"predicted_charges": [...]}` theo thứ tự đầu vào; lỗi trả mã thoát 1 và thông báo trên stderr. Dùng cùng phiên bản thư viện khi lưu/nạp joblib và chỉ nạp artifact tin cậy. Giữ `modeling_common.py` cạnh `predict.py` để giải tuần tự hóa các hàm tạo đặc trưng.

## Kiểm thử

```bash
python -m unittest discover -s 03_SourceCode -p 'test_predict.py' -v
```

Sáu test kiểm tra dict/CSV/CLI, chuẩn hóa đầu vào và các ca lỗi. Test dùng pipeline tạm, không thay thế đánh giá chất lượng mô hình. Kiểm tra tái lập toàn luồng bằng cách chạy hai notebook trong bản sao chỉ có dữ liệu nguồn, mã Python và notebook, chưa có `models/`, `reports/` hoặc `figures/`.

## Kiểm chứng cấu trúc mới (03/12/2026)

- Chạy cả hai notebook bằng kernel mới trong bản sao chỉ có dữ liệu nguồn, notebook và mã Python; không dùng artifact có sẵn.
- Notebook 01: 18 cell code; notebook 02: 17 cell code. Không có cell lỗi ở lần kiểm chứng.
- Bộ kiểm thử `test_predict.py`: 6/6 test đạt; CLI nạp được `best_model.joblib` và dự đoán hai khách hàng mẫu ở tiến trình riêng.
- File CSV gốc giữ nguyên nội dung sau khi chuyển thư mục. Các notebook nháp, hình cũ và artifact trung gian (`models/stages/`) đã được dọn gọn khỏi thư mục làm việc (lịch sử đầy đủ vẫn được lưu trên Git).


## Demo Streamlit T40–T41

Chạy từ thư mục gốc:

```bash
python -m streamlit run 03_SourceCode/app.py
python 03_SourceCode/demo_predict.py --age 45 --bmi 35 --smoker yes --json
```

Giao diện có nhập hồ sơ, hồ sơ mẫu, dự đoán, so sánh thay đổi đầu vào và thông tin mô hình.
Demo dùng `03_SourceCode/models/demo_random_forest.joblib` (bundle Random Forest T28 từ nhánh `tran-tung`), đi kèm `model_metadata.json`. `train_model.py` chỉ ghi lại artifact demo này.
Pipeline chính của notebook 02 vẫn là `models/best_model.joblib`, dùng với CLI `predict.py --model ... --csv ...` hoặc `--json ...`.
Hai mô hình có quy trình huấn luyện khác nhau; số liệu T28 trên giao diện/video là kết quả lịch sử, không phải kết quả notebook 02 hiện tại. Notebook T28 tham chiếu nằm trong lịch sử commit `c1056cb`, đường dẫn `03_SourceCode/notebooks/test.ipynb`.

Video có sẵn: `03_SourceCode/demo/demo_video.mp4`; kịch bản và công cụ dựng video nằm cạnh video, các thư viện bổ sung trong `03_SourceCode/demo/requirements.txt`.

### Kiểm tra bản merge T40–T41 (03/12/2026)

Đã kiểm tra cú pháp 12 file Python và `git diff --check`. Chưa xác nhận lại kiểm thử runtime trên Windows: môi trường Python 3.14.8 với requirements đã ghim bị treo khi import `scipy.special`, trước khi chạy test/CLI/Streamlit. Kết quả kiểm chứng hai notebook phía trên là của lần kiểm tra cấu trúc trước merge.
