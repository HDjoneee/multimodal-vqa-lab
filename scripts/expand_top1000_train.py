"""Add training images to a Top-1000 manifest without changing its vocabulary.

The original image groups stay in the expanded set. Extra images are drawn
within the same QA-density strata to reach the requested total quota.
Development and test manifests are never read or rewritten here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from prepare_data import (
    DATA, DEFAULT_SEED, MIN_QA_PER_IMAGE, TOP_ANSWERS, allocate_strata,
    download_images, joined_rows, question_family,
)


def expand(base_path: Path, target_images: int, seed: int) -> dict:
    base_bytes = base_path.read_bytes()
    base = json.loads(base_bytes)
    vocabulary = base["vocabulary"]
    if len(vocabulary) != TOP_ANSWERS or len(set(vocabulary)) != TOP_ANSWERS:
        raise ValueError("Base manifest must have 1,000 distinct answers")
    answer_to_id = {answer: index for index, answer in enumerate(vocabulary)}

    all_train = joined_rows("train")
    counts = Counter(row["answer"] for row in all_train)
    full_train_vocabulary = sorted(counts, key=lambda answer: (-counts[answer], answer))[:TOP_ANSWERS]
    if vocabulary != full_train_vocabulary:
        raise ValueError("Base vocabulary differs from the official training Top-1000")

    by_image = defaultdict(list)
    for row in all_train:
        if row["answer"] in answer_to_id:
            by_image[row["image_id"]].append(row)
    eligible = defaultdict(list)
    for image_id, rows in by_image.items():
        if len(rows) >= MIN_QA_PER_IMAGE:
            eligible[len(rows)].append(image_id)

    base_rows = base["rows"]
    base_ids = {row["image_id"] for row in base_rows}
    if len(base_ids) != base["stats"]["train"]["images"]:
        raise ValueError("Base image count is inconsistent")
    if target_images <= len(base_ids):
        raise ValueError("target_images must exceed the base image count")
    if len({row["question_id"] for row in base_rows}) != len(base_rows):
        raise ValueError("Base manifest has duplicate question IDs")
    if any(row["answer"] not in answer_to_id or
           row["label_id"] != answer_to_id[row["answer"]] for row in base_rows):
        raise ValueError("Base manifest has incorrect labels")
    for image_id in base_ids:
        if image_id not in by_image or len(by_image[image_id]) < MIN_QA_PER_IMAGE:
            raise ValueError(f"Base image {image_id} is not eligible")

    sizes = {density: len(ids) for density, ids in eligible.items()}
    quotas = allocate_strata(sizes, target_images)
    current = Counter(len(by_image[image_id]) for image_id in base_ids)
    if any(current[density] > quotas[density] for density in current):
        raise ValueError("Target density quota cannot retain the complete base set")

    rng = random.Random(seed)
    selected_ids = set(base_ids)
    for density in sorted(quotas):
        remaining = sorted(set(eligible[density]) - base_ids)
        extra_count = quotas[density] - current[density]
        selected_ids.update(rng.sample(remaining, extra_count))
    assert len(selected_ids) == target_images

    added = []
    for image_id in sorted(selected_ids - base_ids):
        for row in sorted(by_image[image_id], key=lambda item: item["question_id"]):
            added.append({**row, "split": "train",
                          "question_family": question_family(row) or "other",
                          "label_id": answer_to_id[row["answer"]]})
    rows = base_rows + added
    densities = [len(by_image[image_id]) for image_id in selected_ids]
    stats = {
        "questions": len(rows), "images": target_images,
        "eligible_images": sum(sizes.values()),
        "sampling_rate": round(target_images / sum(sizes.values()), 4),
        "density": {"min": min(densities), "max": max(densities),
                    "mean": round(len(rows) / target_images, 2)},
        "eligible_images_by_qa_count": sizes,
        "selected_images_by_qa_count": dict(sorted(Counter(densities).items())),
        "answer_types": dict(Counter(row["answer_type"] for row in rows)),
        "question_families": dict(Counter(row["question_family"] for row in rows)),
        "unique_answers": len({row["label_id"] for row in rows}),
    }
    result = {key: value for key, value in base.items() if key not in ("stats", "rows")}
    result.update({
        "sampling": base["sampling"] + " Original image groups retained; extras drawn per density quota.",
        "base_manifest_sha256": hashlib.sha256(base_bytes).hexdigest(),
        "base_images": len(base_ids), "expansion_seed": seed,
        "stats": {"train": stats}, "rows": rows,
    })
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-manifest", type=Path, default=DATA / "manifest_top1000.json")
    parser.add_argument("--target-images", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED + 4000)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--download-images", action="store_true")
    arguments = parser.parse_args()
    output = arguments.output or DATA / f"manifest_top1000_{arguments.target_images}.json"
    if output.resolve() == arguments.base_manifest.resolve():
        parser.error("Expanded manifest must use a different output path")
    result = expand(arguments.base_manifest, arguments.target_images, arguments.seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                      encoding="utf-8", newline="\n")
    stats = result["stats"]["train"]
    print(f"Wrote {output}: {stats['images']} images, {stats['questions']} questions, "
          f"{stats['unique_answers']} observed answers", flush=True)
    if arguments.download_images:
        download_images(result)
