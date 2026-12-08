"""Make reproducible small GQA balanced splits and fetch selected VG images.

Only official balanced train questions create the Top-1000 answer vocabulary.
Balanced validation images are split by image ID into development and held-out
internal test pools. No GQA test answers are used for training or selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor" / "python"))
try:
    import ijson
except ImportError as error:
    raise ImportError("Install requirements.txt (ijson is needed for GQA streaming)") from error

from prepare_data import allocate_strata

DATA = Path(os.environ.get("VQA_GQA_ROOT", ROOT / "data" / "gqa")).expanduser().resolve()
SEED = 42
TOP_ANSWERS = 1000
MIN_QA = 6
TRAIN_IMAGES = 4000
DEV_IMAGES = 800
TEST_IMAGES = 800
MAX_TRAIN_QA_PER_IMAGE = 12


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def questions(split: str):
    path = DATA / f"{split}_balanced_questions.json"
    with path.open("rb") as source:
        yield from ijson.kvitems(source, "")


def answer(item: dict) -> str:
    return item["answer"].lower().strip()


def selected_images(density: Counter, available: set[str], count: int,
                    seed: int) -> set[str]:
    by_density = defaultdict(list)
    for image_id in available:
        if density[image_id] >= MIN_QA:
            by_density[density[image_id]].append(image_id)
    quotas = allocate_strata({level: len(ids) for level, ids in by_density.items()}, count)
    rng = random.Random(seed)
    selected = set()
    for level in sorted(quotas):
        selected.update(rng.sample(sorted(by_density[level]), quotas[level]))
    if len(selected) != count:
        raise AssertionError("Image allocation failed")
    return selected


def image_metadata() -> dict[str, str]:
    with zipfile.ZipFile(DATA / "image_data.json.zip") as archive:
        names = archive.namelist()
        if len(names) != 1:
            raise ValueError("Unexpected Visual Genome image metadata archive")
        with archive.open(names[0]) as source:
            records = json.load(source)
    return {str(row["image_id"]): row["url"].replace("http://", "https://")
            for row in records}


def row_from_item(qid: str, item: dict, vocabulary: dict[str, int], split: str) -> dict:
    value = answer(item)
    return {"question_id": str(qid), "image_id": str(item["imageId"]),
            "image": f"{item['imageId']}.jpg", "question": item["question"],
            "answer": value, "label_id": vocabulary.get(value, -1),
            "question_type": item.get("types", {}).get("structural", "unknown"),
            "split": split}


def write_manifest(split: str, rows: list[dict], image_ids: set[str],
                   vocabulary: list[str], urls: dict[str, str], source: dict,
                   seed: int, max_train_qa: int | None = None) -> None:
    rows.sort(key=lambda row: row["question_id"])
    observed = {row["label_id"] for row in rows if row["label_id"] >= 0}
    manifest = {
        "source": "GQA v1.2 balanced questions; Visual Genome original images",
        "official_questions_url": source["questions_url"],
        "image_metadata_url": source["visual_genome_image_metadata"]["url"],
        "source_sha256": {item["name"]: item["sha256"] for item in source["members"]},
        "seed": seed, "split": split,
        "sampling": "Image-level density-stratified sampling among images with at least 6 Top-1000 answers",
        "max_train_qa_per_image": max_train_qa,
        "target": "GQA short answer, exact-match classification",
        "oov_policy": "Drop OOV train rows; count OOV dev/test rows incorrect",
        "vocabulary_source": "Full official balanced training questions only",
        "vocabulary": vocabulary,
        "image_urls": {image_id: urls[image_id] for image_id in sorted(image_ids)},
        "stats": {"images": len(image_ids), "questions": len(rows),
                  "in_vocab_questions": sum(row["label_id"] >= 0 for row in rows),
                  "observed_answers": len(observed),
                  "question_types": dict(Counter(row["question_type"] for row in rows))},
        "rows": rows,
    }
    path = DATA / f"manifest_gqa_{split}.json"
    with path.open("w", encoding="utf-8", newline="\n") as target:
        json.dump(manifest, target, ensure_ascii=False, indent=2)
    print(f"Saved {split}: {len(image_ids)} images, {len(rows)} QA, "
          f"{len(observed)} observed answers; {path}", flush=True)


def build_manifests(train_images: int, dev_images: int, test_images: int,
                    seed: int, max_train_qa: int) -> None:
    source = json.loads((DATA / "source_record.json").read_text(encoding="utf-8"))
    print("Counting official balanced train answers...", flush=True)
    counts = Counter()
    all_train_ids = set()
    for _, item in questions("train"):
        counts[answer(item)] += 1
        all_train_ids.add(str(item["imageId"]))
    vocabulary = sorted(counts, key=lambda value: (-counts[value], value))[:TOP_ANSWERS]
    if len(vocabulary) != TOP_ANSWERS:
        raise ValueError("GQA balanced train has fewer than 1,000 answers")
    answer_ids = {value: index for index, value in enumerate(vocabulary)}
    print(f"Top-1000 vocabulary from {sum(counts.values()):,} train questions", flush=True)

    train_density = Counter()
    for _, item in questions("train"):
        if answer(item) in answer_ids:
            train_density[str(item["imageId"])] += 1
    train_ids = selected_images(train_density, all_train_ids, train_images, seed)
    print(f"Selected {len(train_ids)} train images", flush=True)

    val_density = Counter()
    all_val_ids = set()
    for _, item in questions("val"):
        image_id = str(item["imageId"])
        all_val_ids.add(image_id)
        if answer(item) in answer_ids:
            val_density[image_id] += 1
    if train_ids & all_val_ids:
        raise ValueError("Official train and validation share selected image IDs")
    val_ids = sorted(all_val_ids)
    random.Random(seed).shuffle(val_ids)
    half = len(val_ids) // 2
    dev_ids = selected_images(val_density, set(val_ids[:half]), dev_images, seed + 1)
    test_ids = selected_images(val_density, set(val_ids[half:]), test_images, seed + 2)
    assert not (dev_ids & test_ids)
    print(f"Selected {len(dev_ids)} development and {len(test_ids)} held-out images", flush=True)

    train_rows = []
    for qid, item in questions("train"):
        if str(item["imageId"]) in train_ids and answer(item) in answer_ids:
            train_rows.append(row_from_item(qid, item, answer_ids, "train"))
    rows_by_image = defaultdict(list)
    for row in train_rows:
        rows_by_image[row["image_id"]].append(row)
    train_rows = []
    for image_id in sorted(rows_by_image):
        group = sorted(rows_by_image[image_id], key=lambda row: row["question_id"])
        if len(group) > max_train_qa:
            group = random.Random(seed + int(image_id)).sample(group, max_train_qa)
        train_rows.extend(group)
    dev_rows, test_rows = [], []
    for qid, item in questions("val"):
        image_id = str(item["imageId"])
        if image_id in dev_ids:
            dev_rows.append(row_from_item(qid, item, answer_ids, "dev"))
        elif image_id in test_ids:
            test_rows.append(row_from_item(qid, item, answer_ids, "test"))

    urls = image_metadata()
    missing = (train_ids | dev_ids | test_ids) - urls.keys()
    if missing:
        raise ValueError(f"Visual Genome metadata lacks {len(missing)} selected image IDs")
    for split, rows, ids in (("train", train_rows, train_ids),
                             ("dev", dev_rows, dev_ids),
                             ("test", test_rows, test_ids)):
        write_manifest(split, rows, ids, vocabulary, urls, source, seed,
                       max_train_qa if split == "train" else None)


def download_one(image_id: str, url: str) -> tuple[str, str | None]:
    target = DATA / "images" / f"{image_id}.jpg"
    if target.is_file():
        return image_id, None
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != "cs.stanford.edu" or \
       not parsed.path.startswith("/people/rak248/VG_100K"):
        return image_id, f"Unexpected image URL: {url}"
    error = None
    for attempt in range(4):
        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            partial = target.with_suffix(".jpg.part")
            partial.write_bytes(response.content)
            with Image.open(partial) as picture:
                picture.verify()
            partial.replace(target)
            return image_id, None
        except Exception as exc:
            error = str(exc)
            time.sleep(0.5 * (attempt + 1))
    return image_id, error


def download_selected_images(workers: int, include_test: bool) -> None:
    paths = [DATA / "manifest_gqa_train.json", DATA / "manifest_gqa_dev.json"]
    if include_test:
        paths.append(DATA / "manifest_gqa_test.json")
    urls = {}
    for path in paths:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        urls.update(manifest["image_urls"])
    (DATA / "images").mkdir(parents=True, exist_ok=True)
    missing = [(image_id, url) for image_id, url in urls.items()
               if not (DATA / "images" / f"{image_id}.jpg").is_file()]
    print(f"Images required: {len(urls)}; missing: {len(missing)}", flush=True)
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(download_one, image_id, url)
                   for image_id, url in missing]
        for index, future in enumerate(as_completed(futures), 1):
            image_id, error = future.result()
            if error:
                failures.append((image_id, error))
            if index % 100 == 0 or index == len(missing):
                print(f"Downloaded {index}/{len(missing)}; failures: {len(failures)}", flush=True)
    if failures:
        raise RuntimeError(f"Failed to fetch {len(failures)} images; first: {failures[0]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("manifests", "images"), required=True)
    parser.add_argument("--train-images", type=int, default=TRAIN_IMAGES)
    parser.add_argument("--dev-images", type=int, default=DEV_IMAGES)
    parser.add_argument("--test-images", type=int, default=TEST_IMAGES)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-train-qa-per-image", type=int, default=MAX_TRAIN_QA_PER_IMAGE)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--include-test-images", action="store_true")
    args = parser.parse_args()
    if args.stage == "manifests":
        if args.max_train_qa_per_image < MIN_QA:
            parser.error("Training question cap must be at least the minimum eligible density")
        build_manifests(args.train_images, args.dev_images, args.test_images,
                        args.seed, args.max_train_qa_per_image)
    else:
        download_selected_images(args.workers, args.include_test_images)
