"""Build the standalone v6 HTML front end from frozen experiment artifacts."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "patch_attention"
DEMO = ROOT / "demo"


def main() -> None:
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    examples = json.loads((RESULTS / "examples.json").read_text(encoding="utf-8"))
    assert len(examples) == 6
    assert len({row["image_id"] for row in examples}) == 3
    assert all(len(row["attention_weights"]) == 49 for row in examples)
    payload = {"summary": summary, "examples": examples}
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    template = (DEMO / "patch_attention_template.html").read_text(encoding="utf-8")
    assert template.count("__DATA__") == 1
    target = DEMO / "patch_attention.html"
    target.write_text(template.replace("__DATA__", encoded), encoding="utf-8", newline="\n")
    print(f"Wrote {target} with {len(examples)} same-image development examples")


if __name__ == "__main__":
    main()
