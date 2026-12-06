"""Narration script and Vietnamese TTS for the T41 demo video.

Run `python demo/narration.py` to (re)generate the audio and print durations.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from gtts import gTTS
from imageio_ffmpeg import get_ffmpeg_exe

BASE_DIR = Path(__file__).resolve().parent
AUDIO_DIR = BASE_DIR / "audio"
FFMPEG = get_ffmpeg_exe()
PAD = 0.7

SCENES = [
    {
        "id": "01_intro",
        "label": "Giới thiệu",
        "narration": (
            "Xin chào thầy cô và các bạn. Mình là Trần Tùng, nhóm hai mươi mốt, lớp sáu tám "
            "P M một. Đây là demo mô hình dự đoán chi phí bảo hiểm y tế, từ dữ liệu đến "
            "ứng dụng web."
        ),
    },
    {
        "id": "02_data",
        "label": "Dữ liệu",
        "narration": (
            "Bộ dữ liệu có một nghìn ba trăm ba mươi bảy hồ sơ với sáu đặc trưng, mục tiêu là "
            "charges, chi phí y tế tính bằng đô la. Người hút thuốc chỉ chiếm hai mươi phẩy "
            "năm phần trăm nhưng chi phí trung bình cao gấp gần bốn lần. Hút thuốc kết hợp "
            "BMI trên ba mươi tạo ra nhóm chi phí cao nhất, hơn bốn mươi mốt nghìn đô la."
        ),
    },
    {
        "id": "03_pipeline",
        "label": "Pipeline",
        "narration": (
            "Để tránh rò rỉ dữ liệu, tập dữ liệu được chia train và test trước mọi bước xử lý. "
            "Feature engineering, impute, scale và one-hot encoding đều nằm trong Pipeline, nên "
            "cross-validation chỉ học từ fold train. Ba đặc trưng mới là nhóm BMI, nhóm tuổi và "
            "tương tác hút thuốc với BMI. Test set chỉ dùng một lần để đánh giá."
        ),
    },
    {
        "id": "04_results",
        "label": "Kết quả",
        "narration": (
            "Sáu nhóm mô hình đã được so sánh, từ hồi quy tuyến tính, k-NN, Decision Tree đến "
            "Random Forest. Sau khi tinh chỉnh bằng cross-validation trên tập train, Random "
            "Forest tốt nhất với RMSE khoảng bốn nghìn năm trăm chín mươi đô la. Trên tập test, "
            "mô hình đạt RMSE bốn nghìn ba trăm mười một, MAE hai nghìn bốn trăm sáu mươi bảy, "
            "R bình phương không phẩy tám chín chín và MAPE ba mươi phẩy tám phần trăm."
        ),
    },
    {
        "id": "05_demo",
        "label": "Demo ứng dụng",
        "narration": (
            "Đây là giao diện demo xây dựng bằng Streamlit. Mình chọn hồ sơ nam, bốn mươi lăm "
            "tuổi, BMI ba mươi lăm, có hút thuốc và hai con. Bấm dự đoán, mô hình trả về khoảng "
            "bốn mươi ba nghìn bốn trăm sáu mươi tám đô la, cao hơn mức trung bình mười ba "
            "nghìn hai trăm bảy mươi chín rất nhiều. Phân tích what-if cho thấy nếu không hút "
            "thuốc, chi phí giảm khoảng ba mươi ba nghìn chín trăm bốn mươi mốt đô la; nếu BMI "
            "về hai mươi lăm, giảm khoảng mười chín nghìn tám trăm sáu mươi ba đô la. Với hồ sơ "
            "trẻ, không hút thuốc, chi phí chỉ khoảng năm nghìn đô la. Tab mô hình hiển thị chỉ "
            "số test và mức quan trọng của đặc trưng; tab giới thiệu tóm tắt pipeline và giới hạn."
        ),
    },
    {
        "id": "06_conclusion",
        "label": "Kết luận",
        "narration": (
            "Tóm lại, Random Forest đạt R bình phương gần không phẩy chín trên tập test, nhưng "
            "sai số vẫn khoảng bốn nghìn ba trăm đô la và dữ liệu rất nhỏ. Kết quả chỉ phục vụ "
            "học tập, không dùng để ra quyết định bảo hiểm hay y tế. Mã nguồn có trong repository "
            "của nhóm. Cảm ơn thầy cô và các bạn đã theo dõi."
        ),
    },
]


def audio_duration(path: Path) -> float:
    result = subprocess.run(
        [FFMPEG, "-hide_banner", "-i", str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    match = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", result.stderr)
    if not match:
        raise RuntimeError(f"Không đọc được thời lượng: {path}")
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def generate_audio(force: bool = False) -> dict[str, float]:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    durations: dict[str, float] = {}
    for scene in SCENES:
        path = AUDIO_DIR / f"{scene['id']}.mp3"
        if force or not path.exists() or path.stat().st_size < 1024:
            last_error: Exception | None = None
            for attempt in range(3):
                try:
                    gTTS(text=scene["narration"], lang="vi", slow=False).save(path)
                    if path.stat().st_size > 1024:
                        break
                except Exception as error:  # pragma: no cover - network retry
                    last_error = error
            else:
                raise RuntimeError(f"Không tạo được audio cho {scene['id']}") from last_error
        durations[scene["id"]] = audio_duration(path)
    return durations


if __name__ == "__main__":
    durations = generate_audio(force=True)
    total = 0.0
    for scene in SCENES:
        seconds = durations[scene["id"]]
        total += seconds + PAD
        print(f"{scene['id']:<14} {seconds:6.2f}s  {scene['label']}")
    print(f"{'Tổng (kèm đệm)':<14} {total:6.2f}s")
