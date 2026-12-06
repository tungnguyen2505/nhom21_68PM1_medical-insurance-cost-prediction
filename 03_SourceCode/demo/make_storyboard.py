"""Create a 6-frame storyboard image from the final T41 video."""

from __future__ import annotations

import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from imageio_ffmpeg import get_ffmpeg_exe

from narration import PAD, SCENES, generate_audio
from make_video import OUTPUT as VIDEO, media_duration, mmss

BASE_DIR = Path(__file__).resolve().parent
OUT = BASE_DIR / "storyboard.png"
TMP = BASE_DIR / "raw" / "storyboard"
FFMPEG = get_ffmpeg_exe()

FONT_BOLD = "C:/Windows/Fonts/segoeuib.ttf"
FONT_REG = "C:/Windows/Fonts/segoeui.ttf"


def frame_at(seconds: float, path: Path) -> None:
    subprocess.run(
        [
            FFMPEG,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{seconds:.3f}",
            "-i",
            str(VIDEO),
            "-frames:v",
            "1",
            str(path),
        ],
        check=True,
    )


def main() -> None:
    if not VIDEO.exists():
        raise FileNotFoundError(VIDEO)
    TMP.mkdir(parents=True, exist_ok=True)
    durations = generate_audio()
    cursor = 0.0
    moments: list[tuple[str, float]] = []
    for scene in SCENES:
        duration = durations[scene["id"]] + PAD
        if scene["id"] == "05_demo":
            moment = cursor + 2.5 + (duration - 2.5) * 0.55
        else:
            moment = cursor + duration / 2
        moments.append((scene["label"], moment))
        cursor += duration

    cell_w, cell_h = 400, 225
    caption_h = 34
    gap = 16
    margin = 24
    title_h = 54
    width = margin * 2 + cell_w * 3 + gap * 2
    height = title_h + margin + (cell_h + caption_h) * 2 + gap + margin
    canvas = Image.new("RGB", (width, height), "#f8fafc")
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.truetype(FONT_BOLD, 24)
    cap_font = ImageFont.truetype(FONT_REG, 15)
    draw.text((margin, 16), "Storyboard T41 · Video demo 3 phút", font=title_font, fill="#0f172a")
    draw.text((width - margin, 22), f"1280×720 · {mmss(media_duration(VIDEO))}",
              font=cap_font, fill="#475569", anchor="ra")

    for index, (label, moment) in enumerate(moments):
        row, col = divmod(index, 3)
        x = margin + col * (cell_w + gap)
        y = title_h + row * (cell_h + caption_h + gap)
        frame_path = TMP / f"{index + 1:02d}.png"
        frame_at(moment, frame_path)
        frame = Image.open(frame_path).convert("RGB").resize((cell_w, cell_h), Image.LANCZOS)
        canvas.paste(frame, (x, y))
        draw.rectangle((x, y + cell_h, x + cell_w, y + cell_h + caption_h), fill="#ffffff")
        draw.text((x + 10, y + cell_h + 8), f"{index + 1:02d} · {label}", font=cap_font, fill="#0f766e")
        draw.text(
            (x + cell_w - 10, y + cell_h + 8),
            f"{int(moment // 60):02d}:{int(moment % 60):02d}",
            font=cap_font,
            fill="#64748b",
            anchor="ra",
        )

    canvas.save(OUT)
    print(f"Storyboard: {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
