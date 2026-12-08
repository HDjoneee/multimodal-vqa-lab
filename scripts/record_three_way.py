"""Record a 30–60 second walkthrough of the real three-way HTML demo."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor" / "python"))
from playwright.sync_api import sync_playwright

IMAGES = Path(os.environ.get("VQA_IMAGE_ROOT", ROOT / "data" / "images")).resolve()
CHROME = next((path for path in (
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
) if path.is_file()), None)


def main() -> None:
    if CHROME is None:
        raise FileNotFoundError("Chrome or Edge is required")
    output = ROOT / "demo" / "three_way_walkthrough.webm"

    def serve_coco(route):
        relative = urlsplit(route.request.url).path.lstrip("/")
        target = (IMAGES / relative).resolve()
        if not target.is_relative_to(IMAGES) or not target.is_file():
            route.abort()
        else:
            route.fulfill(path=str(target), content_type="image/jpeg")

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=str(CHROME), headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 900},
                                      record_video_dir=str(ROOT / "demo"),
                                      record_video_size={"width": 1440, "height": 900})
        page = context.new_page()
        page.route(re.compile(r"https?://images\.cocodataset\.org/.*"), serve_coco)
        page.goto((ROOT / "demo" / "three_way.html").resolve().as_uri(),
                  wait_until="domcontentloaded")
        cards = page.locator("#gallery .card")
        assert cards.count() >= 20
        page.wait_for_timeout(4000)
        page.locator("#comparison").scroll_into_view_if_needed()
        page.wait_for_timeout(4500)
        page.select_option("#model", "text")
        cards.first.scroll_into_view_if_needed()
        cards.first.locator("img").evaluate("image => image.decode()")
        page.wait_for_timeout(5000)
        page.select_option("#model", "fusion")
        page.wait_for_timeout(5000)
        page.select_option("#model", "finetune")
        page.wait_for_timeout(5000)
        page.select_option("#type", "number")
        cards.first.scroll_into_view_if_needed()
        cards.first.locator("img").evaluate("image => image.decode()")
        page.wait_for_timeout(4500)
        page.select_option("#type", "all")
        page.select_option("#correct", "false")
        cards.first.scroll_into_view_if_needed()
        cards.first.locator("img").evaluate("image => image.decode()")
        page.wait_for_timeout(4500)
        video = page.video
        context.close()
        video.save_as(str(output))
        original = Path(video.path()).resolve()
        if original != output.resolve() and original.parent == (ROOT / "demo").resolve() \
           and original.name.startswith("page@"):
            original.unlink()
        browser.close()
    print(output, output.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
