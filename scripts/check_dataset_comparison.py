"""Open the exported comparison HTML and verify both dataset views render."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor" / "python"))
from playwright.sync_api import sync_playwright

VQA_IMAGES = Path(os.environ.get("VQA_IMAGE_ROOT", ROOT / "data" / "images")).resolve()
GQA_ROOT = Path(os.environ.get("VQA_GQA_ROOT", ROOT / "data" / "gqa")).resolve()
CHROME = next((path for path in (
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
) if path.is_file()), None)


def main() -> None:
    if CHROME is None:
        raise FileNotFoundError("Chrome or Edge is required")

    def serve_image(route):
        parsed = urlsplit(route.request.url)
        if parsed.hostname == "images.cocodataset.org":
            target = (VQA_IMAGES / parsed.path.lstrip("/")).resolve()
            allowed = VQA_IMAGES
        elif parsed.hostname == "cs.stanford.edu" and "/VG_100K" in parsed.path:
            target = (GQA_ROOT / "images" / Path(parsed.path).name).resolve()
            allowed = GQA_ROOT / "images"
        else:
            route.abort()
            return
        if not target.is_relative_to(allowed) or not target.is_file():
            route.abort()
            return
        route.fulfill(path=str(target), content_type="image/jpeg")

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=str(CHROME), headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        page.route(re.compile(r"https?://(?:images\.cocodataset\.org|cs\.stanford\.edu)/.*"),
                   serve_image)
        page.goto((ROOT / "demo" / "dataset_comparison.html").resolve().as_uri(),
                  wait_until="domcontentloaded", timeout=15000)
        assert page.locator("#panels .panel").count() == 2
        for dataset, expected in (("vqa", 12), ("gqa", 10)):
            page.select_option("#dataset", dataset)
            cards = page.locator("#gallery .card")
            assert cards.count() == expected, (dataset, cards.count())
            cards.first.locator("img").evaluate("image => image.decode()")
            assert cards.first.locator("img").evaluate("image => image.naturalWidth > 0")
            assert cards.first.locator(".answer").inner_text()
            print(dataset, "cards:", cards.count(), "first image loaded")
        page.screenshot(path=str(ROOT / "results" / "dataset_comparison_preview.png"),
                        full_page=False)
        browser.close()


if __name__ == "__main__":
    main()
