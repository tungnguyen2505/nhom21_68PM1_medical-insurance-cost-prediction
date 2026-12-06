"""Build the 3-minute T41 demo video.

Pipeline:
    1. Render slides (PIL + matplotlib).
    2. Generate Vietnamese narration (gTTS, cached in demo/audio).
    3. Encode one video segment per scene, with the live app recording in scene 5.
    4. Concatenate video + audio and mux to 04_Video_Demo/demo_video.mp4 at the project root.
    5. Write demo/demo_script.md with timings and narration.

Run from `03_SourceCode/`:

    python demo/make_video.py

Requires: pillow, matplotlib, pandas, gTTS, imageio-ffmpeg.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from imageio_ffmpeg import get_ffmpeg_exe

from narration import AUDIO_DIR, PAD, SCENES, generate_audio
from slides import SLIDE_DIR, render_all

BASE_DIR = Path(__file__).resolve().parent
SEGMENT_DIR = BASE_DIR / "segments"
RAW_DIR = BASE_DIR / "raw"
APP_VIDEO = RAW_DIR / "app_demo.webm"
OUTPUT = BASE_DIR.parents[1] / "04_Video_Demo" / "demo_video.mp4"
SCRIPT_MD = BASE_DIR / "demo_script.md"

FFMPEG = get_ffmpeg_exe()
FPS = 30
DEMO_INTRO_SECONDS = 2.5
APP_TRIM_START = 1.0

SLIDE_FILES = {
    "01_intro": "01_intro.png",
    "02_data": "02_data.png",
    "03_pipeline": "03_pipeline.png",
    "04_results": "04_results.png",
    "05_demo": "04_demo.png",
    "06_conclusion": "06_conclusion.png",
}

VISUALS = {
    "01_intro": "Slide tiêu đề: tên đồ án, nhóm, người thực hiện, R² và RMSE test.",
    "02_data": "Slide dữ liệu: 1.337 hồ sơ, phân bố charges theo smoker, các con số trung bình.",
    "03_pipeline": "Slide pipeline: FE → impute/scale/one-hot → Random Forest; 4 nguyên tắc chống rò rỉ.",
    "04_results": "Slide kết quả: CV RMSE 4 nhóm mô hình, 4 chỉ số test của champion.",
    "05_demo": "Thẻ demo + quay màn hình Streamlit: preset rủi ro cao → dự đoán → what-if → preset trẻ → tab mô hình → tab giới thiệu.",
    "06_conclusion": "Slide kết luận: kết quả, hạn chế, đường dẫn tái lập và lời cảm ơn.",
}


def run(args: list[str]) -> None:
    result = subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg lỗi:\n{' '.join(args)}\n{result.stderr[-3000:]}")


def media_duration(path: Path) -> float:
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


def mmss(seconds: float) -> str:
    minutes, sec = divmod(int(round(seconds)), 60)
    return f"{minutes:02d}:{sec:02d}"


def encode_slide(image: Path, duration: float, out: Path) -> None:
    fade_out = max(duration - 0.3, 0.1)
    vf = (
        "scale=1280:720:force_original_aspect_ratio=decrease,"
        "pad=1280:720:(ow-iw)/2:(oh-ih)/2,"
        "format=yuv420p,"
        "fade=t=in:st=0:d=0.3,"
        f"fade=t=out:st={fade_out:.3f}:d=0.3"
    )
    run(
        [
            "-loop",
            "1",
            "-framerate",
            str(FPS),
            "-i",
            str(image),
            "-t",
            f"{duration:.3f}",
            "-vf",
            vf,
            "-r",
            str(FPS),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(out),
        ]
    )


def encode_app_clip(target_duration: float, out: Path) -> None:
    source_duration = media_duration(APP_VIDEO)
    remaining = source_duration - APP_TRIM_START
    if remaining <= 1:
        raise RuntimeError("Video quay màn hình quá ngắn.")
    factor = target_duration / remaining
    fade_out = max(target_duration - 0.3, 0.1)
    vf = (
        f"trim=start={APP_TRIM_START:.3f}:end={source_duration:.3f},"
        "setpts=(PTS-STARTPTS)*{factor:.6f},"
        "fps={fps},"
        "scale=1280:720:force_original_aspect_ratio=decrease,"
        "pad=1280:720:(ow-iw)/2:(oh-ih)/2,"
        "format=yuv420p,"
        "fade=t=in:st=0:d=0.3,"
        f"fade=t=out:st={fade_out:.3f}:d=0.3"
    ).format(factor=factor, fps=FPS)
    run(
        [
            "-i",
            str(APP_VIDEO),
            "-vf",
            vf,
            "-r",
            str(FPS),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(out),
        ]
    )


def concat_video(parts: list[Path], out: Path) -> None:
    list_path = SEGMENT_DIR / "video_concat.txt"
    list_path.write_text(
        "".join(f"file '{part.as_posix()}'\n" for part in parts), encoding="utf-8"
    )
    run(
        [
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_path),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(out),
        ]
    )


def encode_audio(mp3: Path, duration: float, out: Path) -> None:
    run(
        [
            "-i",
            str(mp3),
            "-af",
            "adelay=350:all=1,apad=pad_dur=0.35",
            "-t",
            f"{duration:.3f}",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(out),
        ]
    )


def concat_audio(parts: list[Path], out: Path) -> None:
    list_path = SEGMENT_DIR / "audio_concat.txt"
    list_path.write_text(
        "".join(f"file '{part.as_posix()}'\n" for part in parts), encoding="utf-8"
    )
    run(
        [
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_path),
            "-c:a",
            "pcm_s16le",
            "-ar",
            "44100",
            "-ac",
            "2",
            str(out),
        ]
    )


def write_script(durations: dict[str, float], total: float) -> None:
    lines = [
        "# Kịch bản video demo T41 — 3 phút",
        "",
        f"**Thời lượng:** {mmss(total)} · **Độ phân giải:** 1280×720 · **Người thực hiện:** Trần Tùng",
        "",
        "Video gồm 6 cảnh: 4 slide phân tích, 1 cảnh quay trực tiếp ứng dụng Streamlit và 1 slide kết luận.",
        "Toàn bộ video được tạo lại bằng `python demo/make_video.py`; audio dùng gTTS tiếng Việt,",
        "có thể thay bằng giọng đọc thật nếu quay lại bản chính thức.",
        "",
        "| Thời gian | Cảnh | Hình ảnh |",
        "|---|---|---|",
    ]
    cursor = 0.0
    for scene in SCENES:
        duration = durations[scene["id"]] + PAD
        lines.append(
            f"| {mmss(cursor)}–{mmss(cursor + duration)} | {scene['label']} | {VISUALS[scene['id']]} |"
        )
        cursor += duration
    lines += ["", "## Lời bình từng cảnh", ""]
    cursor = 0.0
    for scene in SCENES:
        duration = durations[scene["id"]] + PAD
        lines += [
            f"### {mmss(cursor)}–{mmss(cursor + duration)} · {scene['label']}",
            "",
            f"> {scene['narration']}",
            "",
        ]
        cursor += duration
    lines += [
        "## Checklist quay lại bản chính thức",
        "",
        "- [ ] Mở app bằng `streamlit run app.py`, để cửa sổ 1280×720, ẩn sidebar trình duyệt.",
        "- [ ] Quay màn hình 50–60 giây theo đúng thứ tự: preset rủi ro cao → dự đoán → what-if → preset trẻ → tab mô hình → tab giới thiệu.",
        "- [ ] Thay `demo/raw/app_demo.webm` bằng bản quay mới và chạy lại `python demo/make_video.py`.",
        "- [ ] Kiểm tra video bằng `ffprobe`: thời lượng 2:55–3:05, có tiếng, 1280×720.",
        "- [ ] Đối chiếu số liệu trên slide với `models/model_metadata.json` của Random Forest T28.",
        "",
        "## Ghi chú số liệu",
        "",
        "- Champion: Random Forest · T28, CV RMSE 4.590,31; test RMSE 4.311,08; MAE 2.467,26; R² 0,8989; MAPE 30,82%.",
        "- 1.337 hồ sơ sau khi bỏ 1 dòng trùng lặp; test set 268 hồ sơ, chỉ đánh giá một lần.",
        "- Ứng dụng demo huấn luyện lại trên 100% dữ liệu sạch; chỉ số test lấy từ lần đánh giá holdout trong notebook.",
        "",
    ]
    SCRIPT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    SEGMENT_DIR.mkdir(parents=True, exist_ok=True)
    if not APP_VIDEO.exists():
        raise FileNotFoundError(
            f"Thiếu video quay màn hình: {APP_VIDEO}. Chạy demo/record_demo.py trước."
        )

    slides = render_all()
    durations = generate_audio()

    scene_durations = {key: value + PAD for key, value in durations.items()}
    total = sum(scene_durations.values())

    video_parts: list[Path] = []
    audio_parts: list[Path] = []

    for scene in SCENES:
        scene_id = scene["id"]
        duration = scene_durations[scene_id]
        audio_part = SEGMENT_DIR / f"{scene_id}.wav"
        encode_audio(AUDIO_DIR / f"{scene_id}.mp3", duration, audio_part)
        audio_parts.append(audio_part)

        if scene_id != "05_demo":
            video_part = SEGMENT_DIR / f"{scene_id}.mp4"
            encode_slide(slides[scene_id], duration, video_part)
            video_parts.append(video_part)
            continue

        intro_part = SEGMENT_DIR / "05_demo_intro.mp4"
        app_part = SEGMENT_DIR / "05_demo_app.mp4"
        demo_part = SEGMENT_DIR / "05_demo.mp4"
        encode_slide(slides["05_demo"], DEMO_INTRO_SECONDS, intro_part)
        encode_app_clip(duration - DEMO_INTRO_SECONDS, app_part)
        concat_video([intro_part, app_part], demo_part)
        video_parts.append(demo_part)

    video_only = SEGMENT_DIR / "video_only.mp4"
    audio_only = SEGMENT_DIR / "audio_only.wav"
    concat_video(video_parts, video_only)
    concat_audio(audio_parts, audio_only)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    run(
        [
            "-i",
            str(video_only),
            "-i",
            str(audio_only),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(OUTPUT),
        ]
    )

    write_script(durations, total)
    size_mb = OUTPUT.stat().st_size / (1024 * 1024)
    print(f"Video : {OUTPUT} ({size_mb:.1f} MB, {mmss(media_duration(OUTPUT))})")
    print(f"Script: {SCRIPT_MD}")


if __name__ == "__main__":
    main()
