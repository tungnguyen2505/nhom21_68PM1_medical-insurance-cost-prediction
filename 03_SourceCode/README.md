# Mã nguồn

Xem [README trang chủ](../README.md) để biết giới thiệu dự án, dữ liệu và hướng dẫn cài đặt.

Chạy lần lượt `T11_T15_Data_Baseline.ipynb`, `T25_Model_Selection_CV.ipynb`, `T31_T32_Test_Comparison.ipynb`, rồi `02_Modeling_Evaluation.ipynb`. Notebook cuối hoàn thiện T36/T37: xác minh tính tái lập, ghi metric và fingerprint môi trường/dữ liệu, sau đó refit và lưu toàn bộ Pipeline (feature engineering, preprocessing và model) tại `models/best_model.joblib`, rồi kiểm tra nạp lại và dự đoán mẫu. Các notebook tiền xử lý, cross-validation, tuning và đánh giá holdout là các bước trước đó trong chuỗi. Dữ liệu được tìm ở `03_SourceCode/data/insurance.csv` hoặc `data/insurance.csv`.

Notebook `01_EDA_Preprocessing.ipynb` và script `predict.py` chưa được triển khai. Cài các thư viện trong `requirements.txt`, sau đó mở Jupyter từ thư mục gốc dự án để chạy notebook modeling.
