"""Capture four real three-way HTML demo cards for the IEEE paper.

COCO image requests from the unmodified HTML are served from the local
official-image cache, so screenshots render without an external browser fetch.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor" / "python"))
from playwright.sync_api import sync_playwright

DATA = Path(os.environ.get("VQA_DATA_ROOT", ROOT / "data")).expanduser().resolve()
IMAGES = Path(os.environ.get("VQA_IMAGE_ROOT", DATA / "images")).expanduser().resolve()
CASES = (0, 7, 18, 19)


def browser_path() -> Path | None:
    options = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    ]
    return next((path for path in options if path.is_file()), None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper" / "figures")
    args = parser.parse_args()
    chrome = browser_path()
    if chrome is None:
        raise FileNotFoundError("Chrome or Edge is required to capture HTML screenshots")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    html = (ROOT / "demo" / "three_way.html").resolve()
    print(f"Launching {chrome}", flush=True)

    def serve_coco(route):
        relative = urlsplit(route.request.url).path.lstrip("/")
        target = (IMAGES / relative).resolve()
        if not target.is_relative_to(IMAGES) or not target.is_file():
            route.abort()
            return
        route.fulfill(path=str(target), content_type="image/jpeg")

    with sync_playwright() as playwright:
        print("Playwright started", flush=True)
        browser = playwright.chromium.launch(executable_path=str(chrome), headless=True)
        print("Browser started", flush=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000},
                                device_scale_factor=1.5)
        page.route(re.compile(r"https?://images\.cocodataset\.org/.*"), serve_coco)
        page.goto(html.as_uri(), wait_until="domcontentloaded", timeout=15000)
        print("HTML loaded", flush=True)
        page.wait_for_function("document.querySelectorAll('#gallery .card').length >= 21", timeout=15000)
        print("Cards rendered", flush=True)
        cards = page.locator("#gallery .card")
        for index in CASES:
            cards.nth(index).scroll_into_view_if_needed()
            cards.nth(index).locator("img").evaluate(
                "img => img.decode()", timeout=15000,
            )
            target = output / f"three_way_case_{index:02d}.png"
            cards.nth(index).screenshot(path=str(target), animations="disabled")
            print(target)
        browser.close()


if __name__ == "__main__":
    main()
