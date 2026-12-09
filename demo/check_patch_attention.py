"""Check the v6 HTML in a real browser while serving COCO images locally."""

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
EDGE = Path(os.environ.get("VQA_BROWSER_EXECUTABLE",
                        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"))


def main() -> None:
    failures = []
    def local_coco(route):
        relative = urlsplit(route.request.url).path.lstrip("/")
        target = (IMAGES / relative).resolve()
        if target.is_relative_to(IMAGES) and target.is_file():
            route.fulfill(path=str(target), content_type="image/jpeg")
        else:
            route.abort()

    with sync_playwright() as playwright:
        launch_options = {"executable_path": str(EDGE)} if EDGE.is_file() else {}
        browser = playwright.chromium.launch(headless=True, **launch_options)
        page = browser.new_page(viewport={"width": 1440, "height": 1050})
        page.on("pageerror", lambda error: failures.append(str(error)))
        page.route(re.compile(r"https://images\.cocodataset\.org/.*"), local_coco)
        page.goto((ROOT / "demo" / "patch_attention.html").as_uri(),
                  wait_until="domcontentloaded", timeout=15000)
        assert page.locator("#scores .panel").count() == 4
        assert page.locator("#image-choice option").count() == 3
        assert page.locator("#gallery .qa").count() == 2
        assert page.locator("#gallery .heat div").count() == 98
        assert page.locator("#types tbody tr:nth-child(3) td.best").text_content() == "33.26%"
        for image in page.locator("#gallery img").all():
            image.evaluate("el => el.decode()", timeout=15000)
        page.locator("#image-choice").select_option(index=1)
        assert page.locator("#gallery .qa").count() == 2
        assert not failures, failures
        path = ROOT / "results" / "patch_attention" / "pdf_preview" / "ui.png"
        page.screenshot(path=str(path), full_page=True, animations="disabled")
        print("Rendered 4 score cards, 3 image pairs, 98 heat cells, and local COCO images")
        browser.close()


if __name__ == "__main__":
    main()
