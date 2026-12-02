# Dự đoán chi phí bảo hiểm y tế cá nhân

Bài tập lớn Học máy — Medical Insurance Cost Prediction. Dự đoán `charges` (USD) từ `age`, `sex`, `bmi`, `children`, `smoker`, `region`.

## Cấu trúc theo đề bài

```text
Nhom1_68PM1_Medical_Insurance_Cost_Prediction/
├── 01_Report/                    # Báo cáo PDF 15–25 trang (chưa có)
├── 02_Slide/                     # Slide PDF 12–15 trang (chưa có)
├── 03_SourceCode/
│   ├── data/                     # Dữ liệu nguồn và mô tả xuất xứ
│   ├── notebooks/
│   │   ├── 01_EDA_Preprocessing.ipynb
│   │   └── 02_Modeling_Evaluation.ipynb
│   ├── models/
│   │   └── best_model.joblib      # Pipeline hoàn chỉnh dùng để dự đoán
│   ├── figures/
│   │   ├── eda_preprocessing/    # 11 hình chính thức từ notebook 01
│   │   └── modeling/             # 4 hình chính thức từ notebook 02
│   ├── reports/                  # CSV/JSON kết quả, không phải báo cáo PDF
│   ├── examples/new_customers.csv
│   ├── modeling_common.py        # Feature engineering và pipeline dùng chung
│   ├── predict.py
│   ├── test_predict.py
│   ├── requirements.txt
│   └── README.md
└── 04_Video_Demo/                # Video dự phòng khoảng 3 phút (khuyến khích)
```

Tên hai notebook chính và vị trí `03_SourceCode/data/` khớp cấu trúc đề bài. Các notebook nháp/bản T cũ đã được dọn khỏi thư mục làm việc (vẫn lưu trong lịch sử Git nếu cần đối chiếu).

## Chạy nhanh

Tại thư mục gốc dự án, kích hoạt môi trường có các thư viện trong [requirements.txt](03_SourceCode/requirements.txt). Môi trường hiện có trên máy này là `03_SourceCode/venv/`; không đưa môi trường ảo vào gói nộp.

```bash
# Tạo môi trường nếu chưa có (Linux/macOS)
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r 03_SourceCode/requirements.txt
python -m ipykernel install --user --name insurance-ml --display-name "Python Insurance ML"
jupyter lab 03_SourceCode/notebooks
```

Chọn kernel vừa tạo, chạy **Restart Kernel and Run All Cells** cho:

1. [01_EDA_Preprocessing.ipynb](03_SourceCode/notebooks/01_EDA_Preprocessing.ipynb): phân phối, tương quan, dòng trùng, ngoại lai và tiền xử lý.
2. [02_Modeling_Evaluation.ipynb](03_SourceCode/notebooks/02_Modeling_Evaluation.ipynb): baseline, đa mô hình, CV/tuning, curves, đánh giá test, xuất mô hình, phân tích lỗi và feature importance.

Mỗi notebook tự đọc dữ liệu nguồn. Notebook 02 không cần biến từ notebook 01, không cần chạy các bản T và không cần file trung gian có sẵn. Có thể chạy từ gốc dự án hoặc thư mục con; giữ nguyên cấu trúc `03_SourceCode` khi sao chép.

```bash
python 03_SourceCode/predict.py \
  --model 03_SourceCode/models/best_model.joblib \
  --csv 03_SourceCode/examples/new_customers.csv

python -m unittest discover -s 03_SourceCode -p 'test_predict.py' -v
```

Xem [hướng dẫn mã nguồn](03_SourceCode/README.md) để biết đầu vào, đầu ra, chạy tự động và các artifact.

## Đối chiếu rubric

| Yêu cầu | Nơi kiểm tra |
|---|---|
| EDA, missing, outlier, encoding, scaling — 20% | Notebook 01; `modeling_common.py` |
| Pipeline và ít nhất 3 dòng thuật toán — 25% | Notebook 02: tuyến tính, k-NN, cây, Random Forest/Boosting; có Dummy baseline |
| CV và tuning — 20% | Notebook 02: KFold, GridSearchCV, RandomizedSearchCV, learning/validation curves |
| Báo cáo và mã nguồn — 15% | Hai notebook, README, requirements, predict.py và best_model.joblib; **PDF báo cáo còn thiếu** |
| Thuyết trình, demo, vấn đáp — 20% | CLI dự đoán đã có; **slide PDF chưa có**, video khuyến khích |

Quy cách báo cáo và slide được ghi trong [01_Report/README.md](01_Report/README.md) và [02_Slide/README.md](02_Slide/README.md). Việc có đủ cấu trúc thư mục không đồng nghĩa đã hoàn thành toàn bộ rubric.

## Dữ liệu và giới hạn

[Dữ liệu nguồn](03_SourceCode/data/README.md) có 1.338 dòng; loại một bản trùng hoàn toàn còn 1.337. Phép chia chính thức dùng 80/20, seed 42, stratify theo smoker (1.069 train / 268 test). Pipeline fit imputer/scaler/encoder chỉ trên train của từng fold. Mô hình được chọn theo CV RMSE, không theo điểm test.

EDA đã quan sát toàn bộ dữ liệu nên test không phải tập hoàn toàn chưa từng được khảo sát. Thí nghiệm outlier lịch sử trong phần 5 notebook 01 dùng phép chia khác và chỉ dùng đối chiếu chiến lược; không dùng điểm đó để xếp hạng mô hình chính thức. Điểm CV khi tìm siêu tham số là điểm lựa chọn, không phải nested CV độc lập. Các kết quả phản ánh dữ liệu hiện có, không chứng minh quan hệ nhân quả hoặc tự động khái quát sang Việt Nam.

## Chuẩn bị gói nộp

Giữ bốn thư mục theo đề. Khi đóng gói, loại `.git/`, `.idea/`, `03_SourceCode/venv/`, `__pycache__/`, `.ipynb_checkpoints/` và thư mục tạm `03_SourceCode/models/stages/` (nếu sinh lại khi chạy lại notebook 02); giữ `best_model.joblib`, dữ liệu, module Python, hai notebook chính và `requirements.txt`.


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
