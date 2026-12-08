"""Compare the image contribution within VQA v2 and GQA, never across labels.

Both text and frozen-fusion heads are evaluated on the same development
questions within each dataset. Resample images, keeping their questions as a
cluster, for a paired confidence interval on fusion minus text accuracy.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REPLICATES = 10000
SEED = 42


def load(name: str):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def percentile(values: list[float], proportion: float) -> float:
    position = (len(values) - 1) * proportion
    low = int(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (position - low)


def paired(rows: list[dict], filtered: bool) -> dict:
    groups = defaultdict(lambda: [0, 0, 0])
    for row in rows:
        if filtered and row["label_id"] < 0:
            continue
        bucket = groups[row["image_id"]]
        bucket[0] += int(row["models"]["text"]["exact_match"])
        bucket[1] += int(row["models"]["fusion"]["exact_match"])
        bucket[2] += 1
    image_ids = sorted(groups)
    total = sum(groups[i][2] for i in image_ids)
    text_correct = sum(groups[i][0] for i in image_ids)
    fusion_correct = sum(groups[i][1] for i in image_ids)
    rng = random.Random(SEED)
    differences = []
    for _ in range(REPLICATES):
        sample = rng.choices(image_ids, k=len(image_ids))
        gains = sum(groups[i][1] - groups[i][0] for i in sample)
        questions = sum(groups[i][2] for i in sample)
        differences.append(gains / questions)
    differences.sort()
    return {
        "images": len(image_ids), "questions": total,
        "text_accuracy": text_correct / total,
        "fusion_accuracy": fusion_correct / total,
        "fusion_minus_text": (fusion_correct - text_correct) / total,
        "image_bootstrap_95pct_ci": [percentile(differences, 0.025),
                                     percentile(differences, 0.975)],
    }


def main() -> None:
    datasets = {}
    for name, prefix in (("vqa_v2", "scale4000"), ("gqa", "gqa")):
        rows = load(f"{prefix}_predictions.json")
        summary = load(f"{prefix}_summary.json")
        if len({row["question_id"] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate question IDs in {name}")
        datasets[name] = {
            "train_images": summary["train_images"],
            "train_questions": summary["train_questions"],
            "dev_vocab_coverage": summary["dev_vocab_coverage"],
            "filtered_dev": paired(rows, True),
            "unfiltered_dev": paired(rows, False),
        }
    report = {
        "comparison": "Within-dataset frozen-CLIP image contribution",
        "warning": "VQA v2 and GQA have different answer vocabularies and question distributions; absolute accuracies are not a controlled cross-dataset ranking",
        "bootstrap": {"unit": "image", "replicates": REPLICATES, "seed": SEED},
        "datasets": datasets,
    }
    target = RESULTS / "dataset_comparison.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                      encoding="utf-8", newline="\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
