# Dự đoán chi phí bảo hiểm y tế cá nhân

**Medical Insurance Cost Prediction** là đề tài bài tập lớn môn Học máy, sử dụng bài toán hồi quy để dự đoán biến `charges` từ các đặc điểm nhân khẩu học và sức khỏe trong bộ dữ liệu Medical Cost Personal Datasets.

> **Trạng thái:** Đã hoàn thành EDA, huấn luyện và tinh chỉnh mô hình, đánh giá trên tập test và demo Streamlit. Champion là **Random Forest · T28** với **RMSE test 4.311,08**, **MAE 2.467,26**, **R² 0,8989**, **MAPE 30,82%**. Video demo 3 phút và hướng dẫn chạy nằm trong [`03_SourceCode/`](03_SourceCode/).

## Mục tiêu nghiên cứu

- Khảo sát dữ liệu và mối quan hệ giữa các đặc trưng với chi phí y tế cá nhân.
- Xây dựng và so sánh các mô hình hồi quy để dự đoán `charges`.
- Đánh giá sai số trên dữ liệu chưa được dùng để huấn luyện và thảo luận về giới hạn của kết quả.

Kết quả thực nghiệm, quy trình chống rò rỉ dữ liệu và giới hạn được trình bày trong notebook và mục Demo. Dự án phục vụ học tập, không dùng để đưa ra quyết định bảo hiểm hoặc y tế.

## Dữ liệu

File [data/insurance.csv](data/insurance.csv) gồm **1.338 bản ghi và 7 cột**. Sáu cột đầu là đặc trưng đầu vào; `charges` là biến mục tiêu liên tục.

| Cột | Ý nghĩa | Vai trò |
| --- | --- | --- |
| `age` | Tuổi của người được bảo hiểm chính | Đầu vào |
| `sex` | Giới tính: `female`, `male` | Đầu vào |
| `bmi` | Chỉ số khối cơ thể (kg/m²) | Đầu vào |
| `children` | Số con hoặc người phụ thuộc được bảo hiểm | Đầu vào |
| `smoker` | Tình trạng hút thuốc: `yes`, `no` | Đầu vào |
| `region` | Khu vực cư trú tại Mỹ: `northeast`, `northwest`, `southeast`, `southwest` | Đầu vào |
| `charges` | Chi phí y tế cá nhân được tính bởi bảo hiểm, đơn vị USD | Mục tiêu |

Dữ liệu được tải từ [kho GitHub Machine Learning with R datasets](https://github.com/stedy/Machine-Learning-with-R-datasets/blob/master/insurance.csv). Theo đối chiếu của nhóm, file giống với bộ [Medical Cost Personal Datasets trên Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance). Xem [mô tả dữ liệu](data/README.md) để biết thêm thông tin nguồn và ngày tải.

## Cấu trúc dự án

```text
.
├── 01_Report/                  # Báo cáo
├── 02_Slide/                   # Slide thuyết trình
├── 03_SourceCode/
│   ├── notebooks/
│   │   └── test.ipynb          # EDA + modeling + T40/T41 (đã thực thi)
│   ├── app.py                  # Demo Streamlit
│   ├── model_utils.py          # FE + Pipeline dùng chung
│   ├── train_model.py          # Huấn luyện & lưu model
│   ├── predict.py              # CLI dự đoán
│   ├── models/                 # best_model.joblib + metadata
│   ├── demo/                   # Video, storyboard, script, mã quay/dựng
│   ├── requirements.txt
│   └── README.md
├── 04_Video_Demo/              # Bản video nộp kèm (nếu cần)
└── data/
    ├── insurance.csv
    └── README.md
```

Video demo chính nằm trong `03_SourceCode/demo/` để đi kèm mã nguồn và có thể tái lập. Các thư mục rỗng có thể không xuất hiện trên GitHub vì Git chỉ theo dõi tệp.

## Cài đặt và sử dụng

Cần có Python 3, `pip` và Git. Sau khi tải repository về và mở terminal tại thư mục gốc dự án:

```bash
# Tạo và kích hoạt môi trường ảo (Linux/macOS)
python3 -m venv .venv
source .venv/bin/activate

# Cài các thư viện
python -m pip install -r 03_SourceCode/requirements.txt

# Mở Jupyter Notebook
jupyter notebook
```

Trên Windows PowerShell, thay lệnh kích hoạt bằng `.\.venv\Scripts\Activate.ps1`. Mở notebook [`03_SourceCode/notebooks/test.ipynb`](03_SourceCode/notebooks/test.ipynb) và chạy lần lượt từ trên xuống. Notebook dùng đường dẫn `../../data/insurance.csv`, nên kernel cần chạy với cwd là thư mục `notebooks/`.

Các thư viện đã được ghim phiên bản trong [`03_SourceCode/requirements.txt`](03_SourceCode/requirements.txt) (Python 3.15, scikit-learn 1.9.1, pandas 3.1.1, Streamlit 1.68.0). Khi kiểm thử trên môi trường sạch, nên tạo venv mới và chạy lại notebook (T42).

## Demo & video

Chạy giao diện dự đoán:

```bash
cd 03_SourceCode
streamlit run app.py
```

![Demo dự đoán chi phí](03_SourceCode/demo/screenshots/03_prediction.png)

- **Video demo 3 phút:** [`03_SourceCode/demo/demo_video.mp4`](03_SourceCode/demo/demo_video.mp4) — 2:59, 1280×720, thuyết minh tiếng Việt.
- **Storyboard:** [`03_SourceCode/demo/storyboard.png`](03_SourceCode/demo/storyboard.png).
- **Kịch bản & hướng dẫn tái lập:** [`03_SourceCode/README.md`](03_SourceCode/README.md).

Dự đoán nhanh bằng CLI:

```bash
python 03_SourceCode/predict.py --age 45 --sex male --bmi 35 --children 2 --smoker yes --region southeast
# Chi phí dự đoán: $43,468 · Sai số điển hình (RMSE test): ±$4,311
```

## Phương pháp

1. Kiểm tra kiểu dữ liệu, giá trị thiếu, bản ghi trùng lặp và phân phối của các biến.
2. Chia tập huấn luyện và kiểm thử trước khi học các bước tiền xử lý; thực hiện mã hóa biến phân loại trong pipeline để hạn chế rò rỉ dữ liệu.
3. Huấn luyện một mô hình cơ sở, sau đó so sánh với các mô hình hồi quy phù hợp. Dùng kiểm định chéo trên tập huấn luyện khi lựa chọn mô hình hoặc siêu tham số.
4. Đánh giá mô hình cuối cùng trên tập kiểm thử bằng MAE, RMSE và R²; trình bày cách chia dữ liệu, hạt giống ngẫu nhiên và kết quả thực nghiệm.
5. Phân tích sai số và giới hạn của mô hình trước khi rút ra kết luận.

Không dùng tập kiểm thử để lựa chọn mô hình hoặc điều chỉnh siêu tham số.

## Giới hạn

Bộ dữ liệu có kích thước nhỏ và thông tin về thời gian, phương pháp thu thập chưa đầy đủ. Kết quả trên bộ dữ liệu này không tự động đại diện cho chi phí bảo hiểm hiện nay hoặc cho Việt Nam. Cần phân biệt chi phí y tế trong dữ liệu với phí bảo hiểm, số tiền cá nhân tự chi trả và khoản bồi thường; không xem chúng là cùng một đại lượng.

## Trích dẫn dữ liệu

Khi sử dụng bộ dữ liệu trong báo cáo, hãy ghi rõ nguồn, địa chỉ và ngày truy cập; kiểm tra giấy phép trên trang nguồn trước khi tái sử dụng hoặc phân phối. Thông tin chi tiết được lưu tại [data/README.md](data/README.md).
