# Mã nguồn

Xem [README trang chủ](../README.md) để biết giới thiệu dự án, dữ liệu và hướng dẫn cài đặt.

Notebook [02_Modeling_Evaluation.ipynb](./notebooks/02_Modeling_Evaluation.ipynb) thực hiện tiền xử lý trong Pipeline, so sánh và tuning các mô hình bằng cross-validation, đánh giá holdout một lần, rồi lưu mô hình thắng cuộc tại `models/best_model.joblib`. Notebook ưu tiên dữ liệu ở `03_SourceCode/data/insurance.csv` và cũng hỗ trợ bản repo hiện tại lưu dữ liệu tại `data/insurance.csv`.

Notebook `01_EDA_Preprocessing.ipynb` và script `predict.py` chưa được triển khai. Cài các thư viện trong `requirements.txt`, sau đó mở Jupyter từ thư mục gốc dự án để chạy notebook modeling.
