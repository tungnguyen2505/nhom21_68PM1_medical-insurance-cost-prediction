"""Render the 1280x720 slides for the T41 demo video."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent
SLIDE_DIR = BASE_DIR / "slides"
DATA_PATH = BASE_DIR.parent / "data" / "insurance.csv"

W, H = 1280, 720
TEAL = "#0f766e"
TEAL_DARK = "#115e59"
TEAL_DEEP = "#042f2e"
TEAL_LIGHT = "#ccfbf1"
MINT = "#f0fdfa"
SLATE = "#0f172a"
MUTED = "#475569"
BORDER = "#e2e8f0"
ORANGE = "#f59e0b"
WHITE = "#ffffff"

FONT_REG = "C:/Windows/Fonts/segoeui.ttf"
FONT_BOLD = "C:/Windows/Fonts/segoeuib.ttf"
FONT_SEMI = "C:/Windows/Fonts/seguisb.ttf"
FONT_MONO = "C:/Windows/Fonts/consola.ttf"

_font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def font(size: int, weight: str = "regular") -> ImageFont.FreeTypeFont:
    path = {"regular": FONT_REG, "bold": FONT_BOLD, "semi": FONT_SEMI, "mono": FONT_MONO}[weight]
    key = (path, size)
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(path, size)
    return _font_cache[key]


def wrap(draw: ImageDraw.ImageDraw, text: str, f: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if draw.textlength(candidate, font=f) <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def paragraph(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    size: int,
    color: str,
    max_width: int,
    weight: str = "regular",
    line_height: int | None = None,
) -> int:
    f = font(size, weight)
    lines = wrap(draw, text, f, max_width)
    step = line_height or int(size * 1.45)
    x, y = xy
    for line in lines:
        draw.text((x, y), line, font=f, fill=color)
        y += step
    return y


def card(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    fill: str = WHITE,
    outline: str = BORDER,
    radius: int = 18,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def pill(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    size: int = 18,
    fill: str = TEAL,
    fg: str = WHITE,
    pad_x: int = 16,
    pad_y: int = 8,
    weight: str = "semi",
) -> tuple[int, int, int, int]:
    f = font(size, weight)
    tw = int(draw.textlength(text, font=f))
    th = size + 4
    x, y = xy
    box = (x, y, x + tw + pad_x * 2, y + th + pad_y * 2)
    draw.rounded_rectangle(box, radius=(th + pad_y * 2) // 2, fill=fill)
    draw.text((x + pad_x, y + pad_y - 1), text, font=f, fill=fg)
    return box


def header(draw: ImageDraw.ImageDraw, number: str, label: str, title: str, subtitle: str) -> None:
    draw.rectangle((0, 0, 7, H), fill=TEAL)
    pill(draw, (72, 46), f"{number} · {label}", size=17)
    draw.text((72, 92), title, font=font(46, "bold"), fill=SLATE)
    paragraph(draw, (72, 158), subtitle, 21, MUTED, 1100)
    draw.line((72, 664, 1208, 664), fill=BORDER, width=1)
    draw.text((72, 680), "Nhóm 21 · 68PM1 · Trần Tùng", font=font(15), fill=MUTED)
    draw.text((1208, 680), "T40–T41 · 2026", font=font(15), fill=MUTED, anchor="ra")


def gradient_background() -> Image.Image:
    top = np.array([15, 118, 110], dtype=float)
    bottom = np.array([4, 47, 46], dtype=float)
    ramp = np.linspace(0, 1, H)[:, None, None]
    base = top[None, None, :] * (1 - ramp) + bottom[None, None, :] * ramp
    base = np.repeat(base, W, axis=1).astype(np.uint8)
    image = Image.fromarray(base, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.ellipse((760, -260, 1420, 400), fill=(204, 251, 241, 26))
    draw.ellipse((980, 380, 1480, 880), fill=(15, 118, 110, 90))
    draw.ellipse((-220, 480, 360, 1060), fill=(204, 251, 241, 18))
    return Image.alpha_composite(image, overlay).convert("RGB")


def render_intro(path: Path) -> None:
    image = gradient_background()
    draw = ImageDraw.Draw(image)

    pill(draw, (72, 58), "ĐỒ ÁN HỌC MÁY · NHÓM 21 · 68PM1", size=17, fill="#0b5f59", fg=TEAL_LIGHT)

    draw.text((72, 200), "Dự đoán chi phí", font=font(66, "bold"), fill=WHITE)
    draw.text((72, 278), "bảo hiểm y tế", font=font(66, "bold"), fill=WHITE)
    paragraph(
        draw,
        (72, 382),
        "Từ EDA và pipeline chống rò rỉ dữ liệu đến Random Forest và demo Streamlit.",
        24,
        TEAL_LIGHT,
        720,
    )

    draw.text((72, 560), "Trần Tùng · 68PM1", font=font(22, "semi"), fill=WHITE)
    draw.text((72, 594), "Tháng 12 / 2026", font=font(18), fill="#99f6e4")

    # Glass metric card on the right.
    box = (830, 218, 1176, 520)
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.rounded_rectangle(box, radius=26, fill=(255, 255, 255, 26), outline=(204, 251, 241, 90), width=2)
    image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(image)
    draw.text((872, 250), "RANDOM FOREST · T28", font=font(16, "semi"), fill="#99f6e4")
    draw.text((872, 292), "R²", font=font(26, "semi"), fill=TEAL_LIGHT)
    draw.text((872, 326), "0,8989", font=font(64, "bold"), fill=WHITE)
    draw.text((872, 410), "RMSE test", font=font(20), fill=TEAL_LIGHT)
    draw.text((872, 440), "$4.311", font=font(38, "bold"), fill=WHITE)
    draw.text((872, 486), "1.337 hồ sơ · 5-fold CV", font=font(15), fill="#99f6e4")

    image.save(path)


def make_charges_chart(path: Path) -> None:
    df = pd.read_csv(DATA_PATH).drop_duplicates()
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    bins = np.linspace(0, df["charges"].max(), 36)
    ax.hist(
        df.loc[df["smoker"] == "no", "charges"],
        bins=bins,
        color="#5eead4",
        alpha=0.85,
        label="Không hút thuốc",
    )
    ax.hist(
        df.loc[df["smoker"] == "yes", "charges"],
        bins=bins,
        color=ORANGE,
        alpha=0.8,
        label="Có hút thuốc",
    )
    mean_no = df.loc[df["smoker"] == "no", "charges"].mean()
    mean_yes = df.loc[df["smoker"] == "yes", "charges"].mean()
    ax.axvline(mean_no, color=TEAL, linestyle="--", linewidth=1.3)
    ax.axvline(mean_yes, color="#b45309", linestyle="--", linewidth=1.3)
    ax.set_xlabel("charges (USD)", fontsize=9)
    ax.set_ylabel("Số hồ sơ", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.set_title("Phân bố chi phí theo tình trạng hút thuốc", fontsize=10, loc="left", color=SLATE)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def rich_bullet(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    head: str,
    tail: str,
    max_x: int,
    size: int = 19,
    line_height: int = 27,
) -> int:
    fh = font(size, "bold")
    ft = font(size)
    draw.ellipse((x, y + 7, x + 10, y + 17), fill=TEAL)
    tx = x + 26
    draw.text((tx, y), head, font=fh, fill=SLATE)
    first_x = tx + int(draw.textlength(head, font=fh)) + 6
    words = tail.split()
    lines: list[str] = []
    current = ""
    available = max_x - first_x
    for word in words:
        candidate = f"{current} {word}".strip()
        if draw.textlength(candidate, font=ft) <= available or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
            available = max_x - tx
    if current:
        lines.append(current)
    draw.text((first_x, y), lines[0], font=ft, fill=MUTED)
    for index, line in enumerate(lines[1:], start=1):
        draw.text((tx, y + index * line_height), line, font=ft, fill=MUTED)
    return y + len(lines) * line_height


def render_data(path: Path, chart_path: Path) -> None:
    image = Image.new("RGB", (W, H), WHITE)
    draw = ImageDraw.Draw(image)
    header(
        draw,
        "01",
        "DỮ LIỆU",
        "Bài toán & dữ liệu",
        "1.337 hồ sơ sau khi bỏ 1 dòng trùng lặp · 6 đặc trưng · target: charges (USD)",
    )

    bullets = [
        ("1.337 hồ sơ", "× 6 đặc trưng: tuổi, giới tính, BMI, số con, hút thuốc, khu vực."),
        ("Smoker: 20,5%", "hồ sơ nhưng chi phí trung bình gấp 3,8 lần người không hút."),
        ("Smoker + BMI > 30:", "trung bình $41.693 — nhóm đắt nhất."),
        ("Dữ liệu nhỏ,", "thiếu bệnh án, thời gian → chỉ để học tập."),
    ]
    y = 212
    for head, tail in bullets:
        y = rich_bullet(draw, 72, y, head, tail, 620) + 14

    # Small stat strip.
    stats = [("$8.441", "TB không hút thuốc"), ("$32.050", "TB có hút thuốc"), ("$63.770", "charges cao nhất")]
    x = 72
    for value, label in stats:
        card(draw, (x, 520, x + 172, 606), fill=MINT, outline="#ccfbf1", radius=14)
        draw.text((x + 16, 536), value, font=font(23, "bold"), fill=TEAL_DARK)
        draw.text((x + 16, 572), label, font=font(13), fill=MUTED)
        x += 184

    # Chart card.
    card(draw, (648, 204, 1208, 606), fill=WHITE, outline=BORDER, radius=20)
    chart = Image.open(chart_path).convert("RGB")
    chart.thumbnail((520, 330), Image.LANCZOS)
    image.paste(chart, (668, 226))
    draw.text((668, 570), "Nguồn: Medical Cost Personal Dataset", font=font(13), fill=MUTED)

    image.save(path)


def make_cv_chart(path: Path) -> None:
    models = ["Tuyến tính\n(Ridge)", "k-NN\n(T27)", "Decision Tree\n(T28)", "Random Forest\n(T28)"]
    values = [4801.70, 4669.97, 4668.69, 4590.31]
    colors = ["#cbd5e1", "#cbd5e1", "#cbd5e1", TEAL]
    fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=200)
    bars = ax.barh(models, values, color=colors, height=0.55)
    ax.invert_yaxis()
    for bar, value in zip(bars, values):
        ax.text(
            value + 12,
            bar.get_y() + bar.get_height() / 2,
            f"{value:,.0f}".replace(",", "."),
            va="center",
            fontsize=9,
            color=SLATE,
            fontweight="bold" if value == min(values) else "normal",
        )
    ax.set_xlim(4400, 4900)
    ax.set_xlabel("CV RMSE (USD) — thấp hơn tốt hơn", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_title("So sánh 4 nhóm mô hình tốt nhất", fontsize=10, loc="left", color=SLATE)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def render_pipeline(path: Path) -> None:
    image = Image.new("RGB", (W, H), WHITE)
    draw = ImageDraw.Draw(image)
    header(
        draw,
        "02",
        "PIPELINE",
        "Chống rò rỉ dữ liệu & feature engineering",
        "Mọi bước biến đổi nằm trong Pipeline, chỉ học từ train — test giữ nguyên đến lần đánh giá cuối.",
    )

    steps = [
        ("01", "Dữ liệu thô", "1.337 × 6", False),
        ("02", "Feature engineering", "bmi_category · age_group · smoker_bmi", False),
        ("03", "Tiền xử lý", "impute · scale · one-hot encoding", False),
        ("04", "Random Forest", "500 cây · depth 20 · max_features 0.5", True),
        ("05", "Dự đoán", "charges (USD)", False),
    ]
    x = 56
    width = 198
    gap = 23
    for index, (number, title, detail, highlight) in enumerate(steps):
        fill = TEAL if highlight else WHITE
        outline = TEAL if highlight else BORDER
        title_color = WHITE if highlight else SLATE
        detail_color = "#ccfbf1" if highlight else MUTED
        card(draw, (x, 232, x + width, 400), fill=fill, outline=outline, radius=16, width=2)
        draw.text((x + 18, 248), number, font=font(14, "semi"), fill="#5eead4" if highlight else TEAL)
        draw.text((x + 18, 274), title, font=font(18, "bold"), fill=title_color)
        paragraph(draw, (x + 18, 318), detail, 14, detail_color, width - 36, line_height=22)
        if index < len(steps) - 1:
            ax = x + width + 6
            ay = 316
            draw.line((ax, ay, ax + gap - 12, ay), fill=TEAL, width=2)
            draw.polygon([(ax + gap - 12, ay - 5), (ax + gap - 4, ay), (ax + gap - 12, ay + 5)], fill=TEAL)
        x += width + gap

    notes = [
        ("Train/test trước", "Chia 80/20 trước khi tạo feature, impute hay scale."),
        ("Trong Pipeline", "FunctionTransformer + ColumnTransformer + model."),
        ("CV chỉ trên train", "5-fold; GridSearch/RandomizedSearch không thấy test."),
        ("Test dùng 1 lần", "Chỉ đánh giá mô hình thắng CV ở bước cuối."),
    ]
    x = 56
    width = 278
    for title, detail in notes:
        card(draw, (x, 470, x + width, 606), fill=MINT, outline="#ccfbf1", radius=14)
        draw.text((x + 16, 488), title, font=font(17, "bold"), fill=TEAL_DARK)
        paragraph(draw, (x + 16, 522), detail, 14, MUTED, width - 32, line_height=21)
        x += width + 18

    image.save(path)


def render_results(path: Path, chart_path: Path) -> None:
    image = Image.new("RGB", (W, H), WHITE)
    draw = ImageDraw.Draw(image)
    header(
        draw,
        "03",
        "KẾT QUẢ",
        "So sánh mô hình & kết quả test",
        "Tinh chỉnh bằng cross-validation trên train; champion được đánh giá một lần trên 268 hồ sơ test.",
    )

    card(draw, (56, 208, 646, 620), fill=WHITE, outline=BORDER, radius=20)
    chart = Image.open(chart_path).convert("RGB")
    chart.thumbnail((560, 360), Image.LANCZOS)
    image.paste(chart, (72, 226))
    draw.text((72, 588), "Baseline Dummy: RMSE 11.688 → giảm 60,7%", font=font(13), fill=MUTED)

    card(draw, (676, 208, 1208, 620), fill=TEAL_DARK, outline=TEAL_DARK, radius=20)
    draw.text((706, 230), "CHAMPION · RANDOM FOREST T28", font=font(15, "semi"), fill="#99f6e4")
    draw.text((706, 260), "Kết quả trên tập test", font=font(24, "bold"), fill=WHITE)
    draw.line((706, 304, 1178, 304), fill=(204, 251, 241, 90), width=1)

    metrics = [
        ("Test RMSE", "$4.311", "USD"),
        ("Test MAE", "$2.467", "USD"),
        ("R²", "0,8989", ""),
        ("MAPE", "30,82%", ""),
    ]
    positions = [(706, 330), (948, 330), (706, 462), (948, 462)]
    for (label, value, unit), (x, y) in zip(metrics, positions):
        draw.text((x, y), label, font=font(15), fill="#99f6e4")
        draw.text((x, y + 24), value, font=font(36, "bold"), fill=WHITE)
        if unit:
            draw.text((x + draw.textlength(value, font=font(36, "bold")) + 6, y + 38), unit, font=font(13), fill="#99f6e4")

    draw.text((706, 574), "5-fold CV: RMSE $4.590 · R² 0,8431", font=font(14), fill=TEAL_LIGHT)

    image.save(path)


def render_demo_intro(path: Path, screenshot: Path) -> None:
    image = gradient_background()
    draw = ImageDraw.Draw(image)

    pill(draw, (72, 58), "04 · DEMO TRỰC TIẾP", size=17, fill="#0b5f59", fg=TEAL_LIGHT)
    draw.text((72, 132), "Ứng dụng Streamlit", font=font(54, "bold"), fill=WHITE)
    paragraph(
        draw,
        (72, 208),
        "Nhập hồ sơ cá nhân, nhận chi phí dự đoán và xem phân tích what-if ngay trên trình duyệt.",
        22,
        TEAL_LIGHT,
        540,
    )

    bullets = [
        ("Chọn hồ sơ mẫu", "hoặc tự nhập tuổi, BMI, hút thuốc…"),
        ("Dự đoán tức thì", "kèm sai số RMSE và so sánh mức trung bình."),
        ("What-if", "bỏ thuốc, giảm BMI, thêm tuổi — chi phí thay đổi bao nhiêu?"),
    ]
    y = 320
    for head, tail in bullets:
        draw.ellipse((76, y + 8, 88, y + 20), fill="#5eead4")
        draw.text((102, y), head, font=font(19, "bold"), fill=WHITE)
        paragraph(draw, (102, y + 28), tail, 16, TEAL_LIGHT, 470, line_height=23)
        y += 78

    draw.text((72, 604), "streamlit run app.py", font=font(16, "mono"), fill="#99f6e4")

    # App screenshot card.
    card(draw, (660, 150, 1208, 540), fill=WHITE, outline="#99f6e4", radius=22, width=2)
    shot = Image.open(screenshot).convert("RGB")
    shot.thumbnail((500, 300), Image.LANCZOS)
    sx = 684
    sy = 174
    image.paste(shot, (sx, sy))
    # Play badge.
    cx, cy = 660 + (1208 - 660) // 2, 150 + (540 - 150) // 2
    draw.ellipse((cx - 34, cy - 34, cx + 34, cy + 34), fill=TEAL)
    draw.polygon([(cx - 10, cy - 17), (cx - 10, cy + 17), (cx + 19, cy)], fill=WHITE)
    draw.text((684, 486), "Giao diện demo · Streamlit", font=font(13), fill=MUTED)

    image.save(path)


def render_conclusion(path: Path) -> None:
    image = Image.new("RGB", (W, H), WHITE)
    draw = ImageDraw.Draw(image)
    header(
        draw,
        "05",
        "KẾT LUẬN",
        "Kết quả & giới hạn",
        "Mô hình đủ tốt để minh họa quy trình, nhưng chưa đủ để ra quyết định thực tế.",
    )

    columns = [
        (
            "KẾT QUẢ",
            TEAL,
            [
                ("R² test", "0,8989"),
                ("RMSE", "$4.311"),
                ("MAE", "$2.467"),
            ],
        ),
        (
            "HẠN CHẾ",
            ORANGE,
            [
                ("Dữ liệu", "1.337 hồ sơ"),
                ("Thiếu", "bệnh án, thời gian"),
                ("Sai số", "±$4.311 (RMSE)"),
            ],
        ),
        (
            "TÁI LẬP",
            "#2563eb",
            [
                ("Huấn luyện demo", "train_model.py"),
                ("Demo", "app.py · demo_predict.py"),
                ("Video · 04_Video_Demo/", "demo_video.mp4"),
            ],
        ),
    ]
    x = 56
    width = 372
    for title, color, rows in columns:
        card(draw, (x, 214, x + width, 500), fill=WHITE, outline=BORDER, radius=18)
        draw.rectangle((x, 214, x + 8, 500), fill=color)
        draw.text((x + 28, 236), title, font=font(15, "semi"), fill=color)
        y = 282
        for label, value in rows:
            draw.text((x + 28, y), label, font=font(14), fill=MUTED)
            draw.text((x + 28, y + 22), value, font=font(22, "bold"), fill=SLATE)
            y += 66
        x += width + 24

    card(draw, (56, 532, 1208, 620), fill=MINT, outline="#ccfbf1", radius=16)
    draw.text((84, 552), "Cảm ơn thầy cô và các bạn đã theo dõi.", font=font(24, "bold"), fill=TEAL_DARK)
    draw.text(
        (84, 590),
        "github.com/tungnguyen2505/nhom21_68PM1_medical-insurance-cost-prediction",
        font=font(14),
        fill=MUTED,
    )

    image.save(path)


def render_all() -> dict[str, Path]:
    SLIDE_DIR.mkdir(parents=True, exist_ok=True)
    charges_chart = SLIDE_DIR / "chart_charges.png"
    cv_chart = SLIDE_DIR / "chart_cv.png"
    make_charges_chart(charges_chart)
    make_cv_chart(cv_chart)

    paths = {
        "01_intro": SLIDE_DIR / "01_intro.png",
        "02_data": SLIDE_DIR / "02_data.png",
        "03_pipeline": SLIDE_DIR / "03_pipeline.png",
        "04_results": SLIDE_DIR / "04_results.png",
        "05_demo": SLIDE_DIR / "04_demo.png",
        "06_conclusion": SLIDE_DIR / "06_conclusion.png",
    }
    render_intro(paths["01_intro"])
    render_data(paths["02_data"], charges_chart)
    render_pipeline(paths["03_pipeline"])
    render_results(paths["04_results"], cv_chart)
    render_demo_intro(paths["05_demo"], BASE_DIR / "screenshots" / "03_prediction.png")
    render_conclusion(paths["06_conclusion"])
    return paths


if __name__ == "__main__":
    for key, path in render_all().items():
        print(key, path)
