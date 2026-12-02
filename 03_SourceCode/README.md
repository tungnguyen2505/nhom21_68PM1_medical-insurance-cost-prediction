# Mã nguồn

Xem [README trang chủ](../README.md) để biết dữ liệu và cách cài thư viện.

## Dự đoán dữ liệu mới

`predict.py` nhận dict một người hoặc đường dẫn CSV. Cần đúng sáu cột
`age,sex,bmi,children,smoker,region`, không có cột `charges` hay giá trị thiếu.
Tuổi và số con là số nguyên không âm; BMI là số hữu hạn > 0. Các nhóm hợp lệ:
`sex`: female/male; `smoker`: yes/no; `region`: northeast/northwest/southeast/southwest.
Chuỗi phân loại được bỏ khoảng trắng đầu/cuối và chuyển chữ thường. Chuỗi số được
chuyển sang số. Không tự điền dữ liệu thiếu hay giới hạn theo khoảng của tập train.

Dự án chưa cung cấp artifact mô hình chính thức. Trước khi dùng CLI, lưu **toàn bộ
pipeline đã fit**, gồm tiền xử lý, tạo đặc trưng và mô hình, bằng
`joblib.dump(fitted_pipeline, "model.joblib")`. Pipeline phải nhận sáu cột gốc và
trả `charges` theo USD; nếu train log-target, cần gói phép biến đổi ngược trong mô
hình (ví dụ `TransformedTargetRegressor`). Hàm tùy chỉnh của pipeline phải nằm trong
module Python import được, không chỉ trong notebook/`__main__`, để nạp ở tiến trình
mới. Chỉ nạp file joblib từ nguồn đáng tin cậy và dùng cùng phiên bản thư viện với
lúc huấn luyện. Hàm dự đoán không tự fit lại mô hình.

Chạy từ thư mục gốc dự án:

```bash
python 03_SourceCode/predict.py --model model.joblib --csv 03_SourceCode/examples/new_customers.csv
python 03_SourceCode/predict.py --model model.joblib --json '{"age":27,"sex":"female","bmi":23.4,"children":1,"smoker":"no","region":"northeast"}'
```

stdout trả JSON `{"predicted_charges": [...]}` theo thứ tự bản ghi. Có thể lưu bằng
`> predictions.json`. Lỗi được ghi vào stderr và trả exit code khác 0.

Dùng trong Python, khi `03_SourceCode` nằm trong đường dẫn import:

```python
import joblib
from predict import predict

model = joblib.load("model.joblib")
customer = dict(age=27, sex="female", bmi=23.4, children=1,
                smoker="no", region="northeast")
charges = predict(customer, model)[0]
charges_batch = predict("03_SourceCode/examples/new_customers.csv", model)
```

## Kiểm thử

```bash
python -m unittest discover -s 03_SourceCode -p 'test_predict.py' -v
```

Test huấn luyện pipeline GradientBoosting thử nghiệm trên 80% dữ liệu (seed 42),
lưu artifact trong thư mục tạm và chạy CLI ở tiến trình mới. Hai mẫu mới trong
`examples/new_customers.csv` được kiểm tra qua cả dict và CSV, so sánh với kết quả
pipeline gọi trực tiếp. Có kiểm tra đầu vào lỗi, file thiếu và đầu ra không hợp lệ.
Đây là kiểm thử chức năng, chưa phải đánh giá chất lượng mô hình cuối cùng.

## Notebook EDA và tiền xử lý

[01_EDA_Preprocessing.ipynb](notebooks/01_EDA_Preprocessing.ipynb) đã hoàn thiện với Markdown, comment và kết quả chạy đủ 18 cell code không lỗi. Chọn Restart Kernel and Run All Cells; hình lưu ở `figures/eda_preprocessing/`. Notebook gồm EDA, xử lý trùng/ngoại lai, chia train/test và pipeline tiền xử lý chỉ fit trên train. Notebook 02 vẫn là khung trống.
