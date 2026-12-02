# Mã nguồn & Demo

Xem [README trang chủ](../README.md) để biết giới thiệu dự án, dữ liệu và bối cảnh bài toán.

Notebook chính là [`notebooks/test.ipynb`](notebooks/test.ipynb), chứa toàn bộ phần EDA, tiền xử lý, huấn luyện, tinh chỉnh và đánh giá cuối trên tập test (T05, T08, T20–T23, T27–T28, T40–T41).

## Cấu trúc

```text
03_SourceCode/
├── notebooks/
│   └── test.ipynb              # Notebook chính (đã thực thi, có output)
├── app.py                      # Demo Streamlit (T40)
├── model_utils.py              # FE + Pipeline dùng chung
├── train_model.py              # Huấn luyện & lưu artifact
├── predict.py                  # CLI dự đoán
├── models/
│   ├── best_model.joblib       # Champion đã huấn luyện trên 100% dữ liệu sạch
│   └── model_metadata.json     # Siêu tham số, metrics, feature importance
├── demo/
│   ├── demo_video.mp4          # Video demo 3 phút (T41)
│   ├── demo_script.md          # Kịch bản & timeline
│   ├── storyboard.png          # Ảnh storyboard 6 cảnh
│   ├── record_demo.py          # Quay lại app bằng Playwright
│   ├── make_video.py           # Tái lập video
│   └── screenshots/            # Ảnh giao diện cho README/báo cáo
├── .streamlit/config.toml      # Theme teal
└── requirements.txt
```

## Cài đặt

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux/macOS
source .venv/bin/activate

python -m pip install -r 03_SourceCode/requirements.txt
```

Yêu cầu Python 3.10+; notebook được kiểm thử với Python 3.15, scikit-learn 1.9.1, pandas 3.1.1, Streamlit 1.68.

## Chạy notebook

```bash
jupyter notebook 03_SourceCode/notebooks/test.ipynb
```

Notebook dùng đường dẫn `../../data/insurance.csv`, vì vậy cần mở Jupyter từ thư mục gốc dự án hoặc để nguyên thư mục `notebooks/` (kernel chạy với cwd là thư mục notebook).

## Demo Streamlit (T40)

```bash
cd 03_SourceCode
streamlit run app.py
```

Mở `http://localhost:8501`. Giao diện gồm 3 tab:

- **Dự đoán:** chọn preset hoặc tự nhập tuổi, giới tính, BMI, số con, hút thuốc, khu vực → chi phí dự đoán, so sánh với mức trung bình và phân tích what-if.
- **Mô hình & dữ liệu:** CV/test metrics, feature importance, 8 dòng dữ liệu mẫu.
- **Giới thiệu:** pipeline, nguyên tắc chống rò rỉ và giới hạn.

Nếu chưa có `models/best_model.joblib`, app tự huấn luyện lại từ dữ liệu sạch (khoảng 20 giây) rồi cache.

### CLI

```bash
python predict.py --age 45 --sex male --bmi 35 --children 2 --smoker yes --region southeast
# Chi phí dự đoán: $43,468 · Sai số điển hình (RMSE test): ±$4,311

python predict.py --age 28 --sex female --bmi 22.5 --children 0 --smoker no --region northeast --json
```

## Video demo (T41)

- Video: [`demo/demo_video.mp4`](demo/demo_video.mp4) — **2:59**, 1280×720, H.264 + AAC, thuyết minh tiếng Việt.
- Kịch bản: [`demo/demo_script.md`](demo/demo_script.md).
- Storyboard: [`demo/storyboard.png`](demo/storyboard.png).

Tái lập video:

```bash
# 1. Chạy app ở terminal khác
streamlit run app.py

# 2. Quay lại giao diện (Playwright + Chrome)
python demo/record_demo.py

# 3. Render slide, ghép video và audio
python demo/make_video.py
```

Các gói phục vụ quay/dựng video nằm trong [`demo/requirements.txt`](demo/requirements.txt); không cần cài nếu chỉ chạy app. Cần Chrome/Edge đã cài, chạy `python -m playwright install ffmpeg` một lần, và gTTS cần internet khi tạo audio.

## Mô hình & kết quả

- **Champion:** Random Forest · T28 (`n_estimators=500`, `max_depth=20`, `max_features=0.5`, `max_samples=0.85`, `min_samples_split=10`, `min_samples_leaf=8`).
- **CV 5-fold trên train:** RMSE **4.590,31** · MAE **2.611,75** · R² **0,8431**.
- **Test set (268 hồ sơ, đánh giá một lần):** RMSE **4.311,08** · MAE **2.467,26** · R² **0,8989** · MAPE **30,82%**.
- **Baseline Dummy:** RMSE 11.688,80 → champion giảm **60,7%**.

### Chống rò rỉ dữ liệu

1. Chia train/test **trước** mọi bước xử lý.
2. Feature engineering, impute, scale, one-hot encoding nằm trong `Pipeline`.
3. CV và tìm siêu tham số **chỉ trên train**.
4. Test set chỉ dùng **một lần** để đánh giá mô hình thắng CV.

## Giới hạn

- 1.337 hồ sơ sau khi bỏ 1 dòng trùng lặp; thiếu thông tin bệnh án, thời gian và bối cảnh Việt Nam.
- RMSE ±4.311 USD là sai số điển hình, không phải khoảng tin cậy 95%.
- Kết quả chỉ phục vụ học tập, **không dùng** để ra quyết định bảo hiểm hoặc y tế.
