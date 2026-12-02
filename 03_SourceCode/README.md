# Mã nguồn (`03_SourceCode`)

Xem [README trang chủ](../README.md) để biết tổng quan đề tài, cấu trúc dự án, hướng dẫn cài đặt môi trường và thứ tự chạy các notebook.

## Tổng quan thành phần

| Tệp / Thư mục | Mô tả |
| --- | --- |
| [requirements.txt](requirements.txt) | Thư viện ghim phiên bản chính xác (`==`) đã kiểm chứng trên **Python 3.14.10** |
| [predict.py](predict.py) | Module kiểm tra dữ liệu đầu vào (`validate_input`), dự đoán (`predict`) và CLI (`--model`, `--csv` / `--json`) |
| [test_predict.py](test_predict.py) | Bộ kiểm thử tích hợp `unittest` (6 test cases) kiểm tra CLI, Python API và các ca lỗi |
| [examples/new_customers.csv](examples/new_customers.csv) | 2 bản ghi mẫu để chạy thử dự đoán theo lô |
| `notebooks/` | Các notebook thực nghiệm EDA, Modeling, Tuning, Curves, Feature Importance và notebook tổng hợp `01_EDA_Preprocessing.ipynb` đã hoàn thiện; `02_Modeling_Evaluation.ipynb` còn là khung trống |
| `figures/` | 17 biểu đồ PNG xuất ra từ các notebook phân tích |
| `models/` | Thư mục lưu artifact pipeline `.joblib` sau khi chốt mô hình cuối |

---

## Cài đặt nhanh môi trường

Từ **thư mục gốc dự án** (sau khi tạo và kích hoạt môi trường ảo `.venv`):

```bash
python -m pip install --upgrade pip
python -m pip install -r 03_SourceCode/requirements.txt
```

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

### Yêu cầu artifact mô hình (`.joblib`)

Dự án hiện chưa đóng gói sẵn artifact mô hình chính thức trong `03_SourceCode/models/`. Trước khi chạy CLI:

1. Lưu **toàn bộ pipeline đã fit** (gồm tiền xử lý, tạo đặc trưng và mô hình) bằng `joblib.dump(fitted_pipeline, "03_SourceCode/models/model.joblib")`.
2. Pipeline phải nhận đúng 6 cột gốc và trả `charges` theo đơn vị **USD**. Nếu huấn luyện trên `log(charges)`, phải bọc phép biến đổi ngược trong mô hình (ví dụ `TransformedTargetRegressor(func=np.log, inverse_func=np.exp)`).
3. Mọi hàm tùy chỉnh dùng trong pipeline (ví dụ `FunctionTransformer`) phải nằm trong module `.py` import được, không chỉ định nghĩa trong notebook/`__main__`, để nạp thành công ở tiến trình mới.
4. Chỉ nạp file `.joblib` từ nguồn đáng tin cậy và sử dụng cùng phiên bản thư viện trong [requirements.txt](requirements.txt) như lúc huấn luyện.

### Chạy qua CLI

Chạy từ **thư mục gốc dự án**:

```bash
# Dự đoán hàng loạt từ file CSV
python 03_SourceCode/predict.py \
  --model path/to/model.joblib \
  --csv 03_SourceCode/examples/new_customers.csv

# Lưu kết quả JSON ra file
python 03_SourceCode/predict.py \
  --model path/to/model.joblib \
  --csv 03_SourceCode/examples/new_customers.csv > predictions.json

# Dự đoán 1 bản ghi qua JSON (Linux / macOS Bash)
python 03_SourceCode/predict.py \
  --model path/to/model.joblib \
  --json '{"age":27,"sex":"female","bmi":23.4,"children":1,"smoker":"no","region":"northeast"}'
```

Trên **Windows PowerShell**, escape dấu ngoặc kép trong chuỗi `--json`:

```powershell
python 03_SourceCode/predict.py `
  --model path\to\model.joblib `
  --json '{\"age\":27,\"sex\":\"female\",\"bmi\":23.4,\"children\":1,\"smoker\":\"no\",\"region\":\"northeast\"}'
```

- **Đầu ra chuẩn (`stdout`):** JSON `{"predicted_charges": [...]}` theo đúng thứ tự bản ghi đầu vào (exit code `0`).
- **Khi có lỗi:** ghi thông báo `Lỗi: ...` vào `stderr`, không in ra `stdout` và trả exit code `1`.

### Dùng trực tiếp trong Python

Khi `03_SourceCode` nằm trong đường dẫn import (`PYTHONPATH=03_SourceCode` hoặc thêm vào `sys.path`):

```python
import joblib
from predict import predict

model = joblib.load("path/to/model.joblib")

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

Đây là kiểm thử chức năng cho giao diện dự đoán, không thay thế đánh giá chất lượng mô hình cuối cùng.
