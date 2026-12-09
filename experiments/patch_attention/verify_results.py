"""Recompute the v6 evaluation from official annotations and saved answer IDs.

This check does not load model checkpoints or rely on notebook output cells.
Set VQA_DATA_ROOT and VQA_RAW_ROOT when the downloaded data lives elsewhere.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("VQA_DATA_ROOT", ROOT / "data")).resolve()
RAW = Path(os.environ.get("VQA_RAW_ROOT", DATA / "raw")).resolve()
RESULTS = ROOT / "results" / "patch_attention"
SOURCE = ROOT / "experiments" / "patch_attention"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def official_annotations(path: Path) -> dict:
    with zipfile.ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.endswith(".json")]
        assert len(members) == 1
        return {int(row["question_id"]): row for row in
                json.loads(archive.read(members[0]))["annotations"]}


def normalize(value: str) -> str:
    value = value.lower().strip().replace("\n", " ").replace("\t", " ")
    value = re.sub(r"(?<=\d),(?=\d)", "", value)
    value = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", value)
    value = re.sub(r"[^\w\s':.]", " ", value)
    numbers = {"none": "0", "zero": "0", "one": "1", "two": "2",
               "three": "3", "four": "4", "five": "5", "six": "6",
               "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
    contractions = {"dont": "don't", "cant": "can't", "wont": "won't",
                    "isnt": "isn't", "arent": "aren't", "doesnt": "doesn't"}
    return " ".join(contractions.get(numbers.get(w, w), numbers.get(w, w))
                    for w in value.split() if w not in {"a", "an", "the"})


def agreement(answer: str, humans: list[str]) -> float:
    counts = Counter(map(normalize, humans))
    k, n = counts[normalize(answer)], len(humans)
    # Official VQA evaluation averages min(matches/3, 1) across all choices
    # of one of the ten annotators to leave out.
    return (k * min((k - 1) / 3, 1) + (n - k) * min(k / 3, 1)) / n


def check_close(actual: float, expected: float, label: str) -> None:
    if not np.isclose(actual, expected, atol=1e-11, rtol=0):
        raise AssertionError(f"{label}: recomputed {actual} != saved {expected}")


def bootstrap(a: np.ndarray, b: np.ndarray, mask: np.ndarray,
              image_ids: list[int]) -> tuple[float, list[float]]:
    groups: dict[int, list[int]] = defaultdict(list)
    for i in np.flatnonzero(mask):
        groups[image_ids[i]].append(int(i))
    delta = np.array([sum(a[i] - b[i] for i in indices)
                      for indices in groups.values()])
    count = np.array([len(indices) for indices in groups.values()])
    sample = np.random.default_rng(20261210).integers(0, len(groups), (10000, len(groups)))
    replicates = delta[sample].sum(1) / count[sample].sum(1)
    return float(delta.sum() / count.sum()), np.quantile(replicates, [.025, .975]).tolist()


def main() -> None:
    summary = read_json(RESULTS / "summary.json")
    predictions = read_json(RESULTS / "predictions.json")
    frozen = read_json(SOURCE / "fresh_holdout_images.json")
    assert sha256(SOURCE / "fresh_holdout_images.json") == summary["fresh_holdout_manifest_sha256"]
    assert sha256(DATA / "manifest_top1000_4000.json") == frozen["train_manifest_sha256"]
    assert sha256(DATA / "manifest_top1000_dev.json") == frozen["development_manifest_sha256"]
    old_test = Path(os.environ.get("VQA_OLD_TEST_MANIFEST",
                                DATA / "manifest_top1000_test.json")).resolve()
    pilot = Path(os.environ.get("VQA_PILOT_MANIFEST", DATA / "manifest.json")).resolve()
    assert sha256(old_test) == frozen["old_test_manifest_sha256"]
    assert sha256(pilot) == frozen["pilot_manifest_sha256"]
    official_zip = RAW / "v2_Annotations_Val_mscoco.zip"
    assert sha256(official_zip) == frozen["validation_annotation_zip_sha256"]

    train = read_json(DATA / "manifest_top1000_4000.json")
    dev = read_json(DATA / "manifest_top1000_dev.json")
    excluded = {row["image_id"] for row in train["rows"] + dev["rows"]}
    excluded.update(row["image_id"] for row in read_json(old_test)["rows"])
    excluded.update(row["image_id"] for row in read_json(pilot)["rows"]
                    if row["split"] != "train")
    holdout_ids = set(frozen["image_ids"])
    assert len(holdout_ids) == summary["fresh_evaluation_images"] == 700
    assert not holdout_ids & excluded
    assert len(predictions) == summary["fresh_evaluation_all_questions"] == 6598
    assert {row["image_id"] for row in predictions} == holdout_ids
    assert len({row["question_id"] for row in predictions}) == len(predictions)

    annotations = official_annotations(official_zip)
    vocabulary = train["vocabulary"]
    assert len(vocabulary) == 1000 and vocabulary == dev["vocabulary"]
    vocab_id = {answer: index for index, answer in enumerate(vocabulary)}
    image_ids = [row["image_id"] for row in predictions]
    target = np.array([row["label_id"] for row in predictions])
    filtered = target >= 0
    assert int(filtered.sum()) == summary["fresh_evaluation_in_vocabulary_questions"] == 5863
    for row in predictions:
        annotation = annotations[row["question_id"]]
        answer = annotation["multiple_choice_answer"].lower().strip()
        assert row["image_id"] == annotation["image_id"]
        assert row["answer"] == answer
        assert row["label_id"] == vocab_id.get(answer, -1)
        assert row["answer_type"] == annotation["answer_type"]
        assert len(annotation["answers"]) == 10

    seeds, modes = summary["training_seeds"], summary["modes"]
    assert seeds == [42, 43, 44]
    assert modes == ["global", "uniform", "attention", "shuffled"]
    all_scores, exact_scores = {}, {}
    for seed in seeds:
        all_scores[seed], exact_scores[seed] = {}, {}
        for mode in modes:
            ids = [row["prediction_ids"][str(seed)][mode] for row in predictions]
            assert all(isinstance(i, int) and 0 <= i < len(vocabulary) for i in ids)
            all_scores[seed][mode] = np.array([
                agreement(vocabulary[p], [a["answer"] for a in annotations[row["question_id"]]["answers"]])
                for row, p in zip(predictions, ids)], dtype=np.float64)
            exact_scores[seed][mode] = (np.array(ids) == target).astype(np.float64)
            saved = summary["per_seed_fresh_scores"][str(seed)][mode]
            check_close(all_scores[seed][mode].mean(), saved["all_vqa_style"], f"{seed}/{mode}/VQA")
            check_close(exact_scores[seed][mode][filtered].mean(),
                        saved["filtered_exact_match"], f"{seed}/{mode}/EM")

    mean_soft = {mode: np.stack([all_scores[s][mode] for s in seeds]).mean(0) for mode in modes}
    mean_exact = {mode: np.stack([exact_scores[s][mode] for s in seeds]).mean(0) for mode in modes}
    for mode in modes:
        saved = summary["mean_fresh_scores"][mode]
        check_close(mean_soft[mode].mean(), saved["all_vqa_style"], f"mean/{mode}/VQA")
        check_close(mean_exact[mode][filtered].mean(),
                    saved["filtered_exact_match"], f"mean/{mode}/EM")
        for kind in ("yes/no", "number", "other"):
            mask = np.array([row["answer_type"] == kind for row in predictions])
            by_type = summary["fresh_by_answer_type"][kind][mode]
            assert int(mask.sum()) == by_type["questions"]
            check_close(mean_soft[mode][mask].mean(), by_type["all_vqa_style"],
                        f"{kind}/{mode}/VQA")

    for name, a, b in (("uniform_minus_global", "uniform", "global"),
                       ("attention_minus_uniform", "attention", "uniform"),
                       ("attention_minus_shuffled", "attention", "shuffled"),
                       ("attention_minus_global", "attention", "global")):
        saved = summary["paired_comparisons"][name]
        for key, left, right, mask in (
            ("all_vqa_style", mean_soft[a], mean_soft[b], np.ones(len(predictions), dtype=bool)),
            ("filtered_exact_match", mean_exact[a], mean_exact[b], filtered),
        ):
            difference, ci95 = bootstrap(left, right, mask, image_ids)
            check_close(difference, saved[key]["difference"], f"{name}/{key}/difference")
            for calculated, recorded in zip(ci95, saved[key]["ci95"]):
                check_close(calculated, recorded, f"{name}/{key}/CI")
    print("Verified official labels, 700-image exclusion, 12 prediction sets, all scores and 10,000-sample paired intervals")


if __name__ == "__main__":
    main()
