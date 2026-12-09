"""Freeze a new image-disjoint VQA v2 evaluation cohort before training.

The selection only uses official validation annotations to apply the fixed
Top-1000/minimum-density eligibility rule. It never examines model predictions.
Existing pilot, v4 development, and v4 internal-test images are excluded.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("VQA_DATA_ROOT", ROOT / "data")).resolve()
RAW = Path(os.environ.get("VQA_RAW_ROOT", DATA / "raw")).resolve()
IMAGES = Path(os.environ.get("VQA_IMAGE_ROOT", DATA / "images")).resolve()
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_data import joined_rows  # noqa: E402

TARGET = Path(__file__).with_name("fresh_holdout_images.json")
SEED = 20261209
TARGET_IMAGES = 700
MIN_IN_VOCAB_QA = 6


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build() -> dict:
    train_path = DATA / "manifest_top1000_4000.json"
    dev_path = DATA / "manifest_top1000_dev.json"
    test_path = Path(os.environ.get("VQA_OLD_TEST_MANIFEST",
                                    DATA / "manifest_top1000_test.json")).resolve()
    pilot_path = Path(os.environ.get("VQA_PILOT_MANIFEST",
                                     DATA / "manifest.json")).resolve()
    for path in (train_path, dev_path, test_path, pilot_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    train, dev, test, pilot = [json.loads(path.read_text(encoding="utf-8"))
                               for path in (train_path, dev_path, test_path, pilot_path)]
    vocabulary = set(train["vocabulary"])
    assert len(vocabulary) == 1000
    train_ids = {row["image_id"] for row in train["rows"]}
    dev_ids = {row["image_id"] for row in dev["rows"]}
    test_ids = {row["image_id"] for row in test["rows"]}
    pilot_ids = {row["image_id"] for row in pilot["rows"] if row["split"] != "train"}
    excluded = train_ids | dev_ids | test_ids | pilot_ids
    assert len(train_ids) == 4000 and len(dev_ids) == len(test_ids) == 800

    eligible_counts: Counter[int] = Counter()
    total_counts: Counter[int] = Counter()
    for row in joined_rows("val"):
        image_id = row["image_id"]
        if image_id in excluded:
            continue
        total_counts[image_id] += 1
        eligible_counts[image_id] += row["answer"] in vocabulary
    candidates = sorted(image_id for image_id, count in eligible_counts.items()
                        if count >= MIN_IN_VOCAB_QA
                        and (IMAGES / "val2014" /
                             f"COCO_val2014_{image_id:012d}.jpg").is_file())
    if len(candidates) < TARGET_IMAGES:
        raise RuntimeError(f"Need {TARGET_IMAGES} local eligible images; found {len(candidates)}")
    selected = sorted(random.Random(SEED).sample(candidates, TARGET_IMAGES))
    assert not set(selected) & excluded
    return {
        "dataset": "VQA v2 official validation, new internal image holdout",
        "selection_rule": "Exclude v4 train/dev/test and pilot dev/test images; require >=6 Top-1000 majority-answer questions and an available local COCO image; sample 700 image IDs uniformly with fixed seed before training",
        "seed": SEED,
        "min_in_vocabulary_questions_per_image": MIN_IN_VOCAB_QA,
        "candidate_images": len(candidates),
        "selected_images": len(selected),
        "selected_total_questions": sum(total_counts[i] for i in selected),
        "selected_in_vocabulary_questions": sum(eligible_counts[i] for i in selected),
        "train_manifest_sha256": sha(train_path),
        "development_manifest_sha256": sha(dev_path),
        "old_test_manifest_sha256": sha(test_path),
        "pilot_manifest_sha256": sha(pilot_path),
        "validation_annotation_zip_sha256": sha(RAW / "v2_Annotations_Val_mscoco.zip"),
        "validation_question_zip_sha256": sha(RAW / "v2_Questions_Val_mscoco.zip"),
        "image_ids": selected,
    }


def main() -> None:
    proposed = build()
    if TARGET.is_file():
        frozen = json.loads(TARGET.read_text(encoding="utf-8"))
        if frozen != proposed:
            raise RuntimeError("Frozen evaluation-image manifest does not match the local data")
        print(f"Verified {TARGET}: {len(frozen['image_ids'])} fixed images")
    else:
        TARGET.write_text(json.dumps(proposed, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")
        print(f"Frozen {TARGET}: {len(proposed['image_ids'])} images, "
              f"{proposed['selected_total_questions']} total QA")


if __name__ == "__main__":
    main()
