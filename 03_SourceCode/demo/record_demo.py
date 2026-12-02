"""Record the Streamlit demo and capture screenshots (T40/T41).

Start the app first (from `03_SourceCode/`):

    streamlit run app.py

Then run:

    python demo/record_demo.py

Outputs:
    demo/raw/app_demo.webm       - screen recording used by the T41 video
    demo/screenshots/*.png       - stills for README and slides
"""

from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Page, sync_playwright

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw"
SHOT_DIR = BASE_DIR / "screenshots"
URL = "http://localhost:8501"

VIEWPORT = {"width": 1280, "height": 720}


def settle(page: Page, ms: int = 1200) -> None:
    page.wait_for_timeout(ms)


def scroll_main(page: Page, delta: int, pause: int = 900) -> None:
    page.mouse.move(VIEWPORT["width"] / 2, VIEWPORT["height"] / 2)
    page.mouse.wheel(0, delta)
    settle(page, pause)


def open_preset(page: Page, name: str) -> None:
    page.locator('[data-testid="stSelectbox"]').first.click()
    settle(page, 700)
    page.get_by_text(name, exact=True).click()
    settle(page, 1400)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    SHOT_DIR.mkdir(parents=True, exist_ok=True)
    for old in RAW_DIR.glob("*.webm"):
        old.unlink()

    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        context = browser.new_context(
            viewport=VIEWPORT,
            device_scale_factor=1.5,
            record_video_dir=str(RAW_DIR),
            record_video_size=VIEWPORT,
            locale="vi-VN",
        )
        page = context.new_page()
        page.goto(URL, wait_until="networkidle")
        page.get_by_text("Dự đoán chi phí bảo hiểm y tế").first.wait_for(timeout=30_000)
        settle(page, 4000)

        page.screenshot(path=str(SHOT_DIR / "01_home.png"))

        # 1) High-risk profile via preset.
        open_preset(page, "Người hút thuốc, BMI cao")
        settle(page, 2500)
        page.screenshot(path=str(SHOT_DIR / "02_form_filled.png"))

        page.get_by_role("button", name="Dự đoán chi phí").click()
        page.get_by_text("CHI PHÍ Y TẾ DỰ ĐOÁN").wait_for(timeout=20_000)
        settle(page, 4000)
        page.screenshot(path=str(SHOT_DIR / "03_prediction.png"))

        # 2) What-if analysis.
        scroll_main(page, 520, pause=1500)
        settle(page, 3500)
        page.screenshot(path=str(SHOT_DIR / "04_whatif.png"))

        # 3) Low-risk profile for contrast.
        scroll_main(page, -1600, pause=1000)
        open_preset(page, "Người trẻ, không hút thuốc")
        settle(page, 1500)
        page.get_by_role("button", name="Dự đoán chi phí").click()
        settle(page, 3500)
        page.screenshot(path=str(SHOT_DIR / "05_prediction_low.png"))

        # 4) Model tab.
        page.get_by_text("Mô hình & dữ liệu", exact=False).click()
        settle(page, 4000)
        page.screenshot(path=str(SHOT_DIR / "06_model.png"))

        scroll_main(page, 480, pause=1200)
        settle(page, 3500)
        page.screenshot(path=str(SHOT_DIR / "07_importance.png"))

        # 5) About tab.
        page.get_by_text("Giới thiệu", exact=False).click()
        settle(page, 4000)
        page.screenshot(path=str(SHOT_DIR / "08_about.png"))

        scroll_main(page, 520, pause=1500)
        settle(page, 3500)
        page.screenshot(path=str(SHOT_DIR / "09_limits.png"))

        context.close()
        browser.close()

    videos = sorted(RAW_DIR.glob("*.webm"), key=lambda p: p.stat().st_mtime)
    if videos:
        print(f"Video : {videos[-1]} ({videos[-1].stat().st_size / 1e6:.1f} MB)")
    print(f"Stills: {SHOT_DIR}")


if __name__ == "__main__":
    main()
