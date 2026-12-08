"""Compare the frozen 2,000- and 4,000-image runs on the same development QA.

Bootstrap resamples entire images so questions sharing an image stay together.
The held-out test manifest and its images are not accessed.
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


def read_json(name: str):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def percentile(sorted_values: list[float], p: float) -> float:
    index = (len(sorted_values) - 1) * p
    low = int(index)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (index - low)


def compare(old: dict, new: dict, mode: str, filtered: bool) -> dict:
    groups = defaultdict(lambda: [0, 0, 0])
    for qid, prior in old.items():
        current = new[qid]
        if filtered and prior["label_id"] < 0:
            continue
        bucket = groups[prior["image_id"]]
        bucket[0] += int(prior["models"][mode]["exact_match"])
        bucket[1] += int(current["models"][mode]["exact_match"])
        bucket[2] += 1
    image_ids = sorted(groups)
    n = len(image_ids)
    old_correct = sum(groups[i][0] for i in image_ids)
    new_correct = sum(groups[i][1] for i in image_ids)
    questions = sum(groups[i][2] for i in image_ids)
    observed = (new_correct - old_correct) / questions

    rng = random.Random(SEED)
    differences = []
    for _ in range(REPLICATES):
        sample = rng.choices(image_ids, k=n)
        gain = sum(groups[i][1] - groups[i][0] for i in sample)
        total = sum(groups[i][2] for i in sample)
        differences.append(gain / total)
    differences.sort()
    return {
        "images": n, "questions": questions,
        "old_accuracy": old_correct / questions,
        "new_accuracy": new_correct / questions,
        "difference": observed,
        "image_bootstrap_95pct_ci": [percentile(differences, 0.025),
                                     percentile(differences, 0.975)],
    }


def main() -> None:
    old_rows = read_json("top1000_predictions.json")
    new_rows = read_json("scale4000_predictions.json")
    old = {row["question_id"]: row for row in old_rows}
    new = {row["question_id"]: row for row in new_rows}
    if len(old) != len(old_rows) or len(new) != len(new_rows) or old.keys() != new.keys():
        raise ValueError("Development question IDs differ or are duplicated")
    for qid in old:
        for field in ("image_id", "question", "answer", "answer_type", "label_id"):
            if old[qid][field] != new[qid][field]:
                raise ValueError(f"Development question {qid} differs in {field}")

    old_summary = read_json("top1000_summary.json")
    new_summary = read_json("scale4000_summary.json")
    if old_summary["train_images"] != 2000 or new_summary["train_images"] != 4000:
        raise ValueError("Unexpected training-set sizes")
    if new_summary["base_manifest_sha256"] != "5836493a7ee85bd25b21c5c5b28dc12a9a8281f64a3b51724759e8dfd13d7842":
        raise ValueError("Expanded run did not start from the frozen v3 training manifest")
    if new_summary["dev_manifest_sha256"] != "cb7c523f9ee3843a41a503a09e1115699643f2df82fd2c3a67505d91b92f9b91":
        raise ValueError("Expanded run did not use the frozen v3 development manifest")

    report = {
        "comparison": "v3 2000-image baseline versus added-data 4000-image run",
        "split": "development only; held-out 800-image test untouched",
        "bootstrap": {"unit": "image", "replicates": REPLICATES, "seed": SEED},
        "models": {
            mode: {subset: compare(old, new, mode, filtered)
                   for subset, filtered in (("filtered_dev", True), ("unfiltered_dev", False))}
            for mode in ("text", "fusion")
        },
        "observed_train_answers": {"old": old_summary["train_observed_answers"],
                                   "new": new_summary["train_observed_answers"]},
        "dev_questions_with_unseen_train_class": {
            "old": old_summary["dev_unseen_class_questions"],
            "new": new_summary["dev_unseen_class_questions"],
        },
    }
    target = RESULTS / "scale4000_comparison.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                      encoding="utf-8", newline="\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
