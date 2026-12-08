"""Export one static HTML page comparing VQA v2 and GQA subset experiments."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DEMO = ROOT / "demo"


def read(name: str):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def examples(dataset: str, rows: list[dict], types: list[str]) -> list[dict]:
    chosen = []
    for category in types:
        group = [row for row in rows
                 if row["answer_type" if dataset == "vqa" else "question_type"] == category]
        for correct in (True, False):
            candidates = [row for row in group
                          if row["models"]["fusion"]["exact_match"] == correct]
            candidates.sort(key=lambda row: row["models"]["fusion"]["confidence"],
                            reverse=True)
            for row in candidates[:2 if dataset == "vqa" else 1]:
                chosen.append({
                    "dataset": dataset, "question_id": row["question_id"],
                    "image_id": row["image_id"],
                    "image_url": (f"http://images.cocodataset.org/{row['image']}"
                                  if dataset == "vqa" else row["image_url"]),
                    "question": row["question"], "answer": row["answer"],
                    "question_type": category, "models": row["models"],
                })
    return chosen


def main() -> None:
    vqa_summary = read("scale4000_summary.json")
    gqa_summary = read("gqa_summary.json")
    vqa_rows = read("scale4000_predictions.json")
    gqa_rows = read("gqa_predictions.json")
    payload = {
        "summaries": {"vqa": vqa_summary, "gqa": gqa_summary},
        "final_tests": {name: read(f"{name}_final_test_summary.json")
                        for name in ("vqa", "gqa")},
        "final_significance": {name: read(f"{name}_final_significance.json")
                               for name in ("vqa", "gqa")},
        "samples": examples("vqa", vqa_rows, ["yes/no", "number", "other"])
                   + examples("gqa", gqa_rows,
                              sorted(gqa_summary["by_question_type"])),
    }
    encoded = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    template = (DEMO / "dataset_comparison_template.html").read_text(encoding="utf-8")
    html = template.replace("__DATA__", encoded)
    assert "__DATA__" not in html and "data:image/" not in html
    target = DEMO / "dataset_comparison.html"
    target.write_text(html, encoding="utf-8", newline="\n")
    print(f"Wrote {target} with {len(payload['samples'])} real development cases")


if __name__ == "__main__":
    main()
