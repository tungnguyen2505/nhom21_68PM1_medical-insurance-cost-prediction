# Kịch bản video demo T41 — 3 phút

**Thời lượng:** 03:00 · **Độ phân giải:** 1280×720 · **Người thực hiện:** Trần Tùng

Video gồm 6 cảnh: 4 slide phân tích, 1 cảnh quay trực tiếp ứng dụng Streamlit và 1 slide kết luận.
Toàn bộ video được tạo lại bằng `python demo/make_video.py`; audio dùng gTTS tiếng Việt,
có thể thay bằng giọng đọc thật nếu quay lại bản chính thức.

| Thời gian | Cảnh | Hình ảnh |
|---|---|---|
| 00:00–00:16 | Giới thiệu | Slide tiêu đề: tên đồ án, nhóm, người thực hiện, R² và RMSE test. |
| 00:16–00:41 | Dữ liệu | Slide dữ liệu: 1.337 hồ sơ, phân bố charges theo smoker, các con số trung bình. |
| 00:41–01:08 | Pipeline | Slide pipeline: FE → impute/scale/one-hot → Random Forest; 4 nguyên tắc chống rò rỉ. |
| 01:08–01:43 | Kết quả | Slide kết quả: CV RMSE 4 nhóm mô hình, 4 chỉ số test của champion. |
| 01:43–02:35 | Demo ứng dụng | Thẻ demo + quay màn hình Streamlit: preset rủi ro cao → dự đoán → what-if → preset trẻ → tab mô hình → tab giới thiệu. |
| 02:35–03:00 | Kết luận | Slide kết luận: kết quả, hạn chế, đường dẫn tái lập và lời cảm ơn. |

## Lời bình từng cảnh

### 00:00–00:16 · Giới thiệu

> Xin chào thầy cô và các bạn. Mình là Trần Tùng, nhóm hai mươi mốt, lớp sáu tám P M một. Đây là demo mô hình dự đoán chi phí bảo hiểm y tế, từ dữ liệu đến ứng dụng web.

### 00:16–00:41 · Dữ liệu

> Bộ dữ liệu có một nghìn ba trăm ba mươi bảy hồ sơ với sáu đặc trưng, mục tiêu là charges, chi phí y tế tính bằng đô la. Người hút thuốc chỉ chiếm hai mươi phẩy năm phần trăm nhưng chi phí trung bình cao gấp gần bốn lần. Hút thuốc kết hợp BMI trên ba mươi tạo ra nhóm chi phí cao nhất, hơn bốn mươi mốt nghìn đô la.

### 00:41–01:08 · Pipeline

> Để tránh rò rỉ dữ liệu, tập dữ liệu được chia train và test trước mọi bước xử lý. Feature engineering, impute, scale và one-hot encoding đều nằm trong Pipeline, nên cross-validation chỉ học từ fold train. Ba đặc trưng mới là nhóm BMI, nhóm tuổi và tương tác hút thuốc với BMI. Test set chỉ dùng một lần để đánh giá.

### 01:08–01:43 · Kết quả

> Sáu nhóm mô hình đã được so sánh, từ hồi quy tuyến tính, k-NN, Decision Tree đến Random Forest. Sau khi tinh chỉnh bằng cross-validation trên tập train, Random Forest tốt nhất với RMSE khoảng bốn nghìn năm trăm chín mươi đô la. Trên tập test, mô hình đạt RMSE bốn nghìn ba trăm mười một, MAE hai nghìn bốn trăm sáu mươi bảy, R bình phương không phẩy tám chín chín và MAPE ba mươi phẩy tám phần trăm.

### 01:43–02:35 · Demo ứng dụng

> Đây là giao diện demo xây dựng bằng Streamlit. Mình chọn hồ sơ nam, bốn mươi lăm tuổi, BMI ba mươi lăm, có hút thuốc và hai con. Bấm dự đoán, mô hình trả về khoảng bốn mươi ba nghìn bốn trăm sáu mươi tám đô la, cao hơn mức trung bình mười ba nghìn hai trăm bảy mươi chín rất nhiều. Phân tích what-if cho thấy nếu không hút thuốc, chi phí giảm khoảng ba mươi ba nghìn chín trăm bốn mươi mốt đô la; nếu BMI về hai mươi lăm, giảm khoảng mười chín nghìn tám trăm sáu mươi ba đô la. Với hồ sơ trẻ, không hút thuốc, chi phí chỉ khoảng năm nghìn đô la. Tab mô hình hiển thị chỉ số test và mức quan trọng của đặc trưng; tab giới thiệu tóm tắt pipeline và giới hạn.

### 02:35–03:00 · Kết luận

> Tóm lại, Random Forest đạt R bình phương gần không phẩy chín trên tập test, nhưng sai số vẫn khoảng bốn nghìn ba trăm đô la và dữ liệu rất nhỏ. Kết quả chỉ phục vụ học tập, không dùng để ra quyết định bảo hiểm hay y tế. Mã nguồn có trong repository của nhóm. Cảm ơn thầy cô và các bạn đã theo dõi.

## Checklist quay lại bản chính thức

- [ ] Mở app bằng `streamlit run app.py`, để cửa sổ 1280×720, ẩn sidebar trình duyệt.
- [ ] Quay màn hình 50–60 giây theo đúng thứ tự: preset rủi ro cao → dự đoán → what-if → preset trẻ → tab mô hình → tab giới thiệu.
- [ ] Thay `demo/raw/app_demo.webm` bằng bản quay mới và chạy lại `python demo/make_video.py`.
- [ ] Kiểm tra video bằng `ffprobe`: thời lượng 2:55–3:05, có tiếng, 1280×720.
- [ ] Đối chiếu số liệu trên slide với `models/model_metadata.json` của Random Forest T28.

## Ghi chú số liệu

- Champion: Random Forest · T28, CV RMSE 4.590,31; test RMSE 4.311,08; MAE 2.467,26; R² 0,8989; MAPE 30,82%.
- 1.337 hồ sơ sau khi bỏ 1 dòng trùng lặp; test set 268 hồ sơ, chỉ đánh giá một lần.
- Ứng dụng demo huấn luyện lại trên 100% dữ liệu sạch; chỉ số test lấy từ lần đánh giá holdout trong notebook.
