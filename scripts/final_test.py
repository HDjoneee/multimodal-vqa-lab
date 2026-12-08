"""Evaluate frozen VQA v4 or GQA v5 checkpoints once on held-out images.

Run only after all training choices have been fixed. Preflight checks archived
development predictions before reading the held-out test manifest. The script
does not train, select epochs, or calibrate temperatures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
VQA_DATA = Path(os.environ.get("VQA_DATA_ROOT", ROOT / "data")).resolve()
VQA_IMAGES = Path(os.environ.get("VQA_IMAGE_ROOT", VQA_DATA / "images")).resolve()
GQA_DATA = Path(os.environ.get("VQA_GQA_ROOT", ROOT / "data" / "gqa")).resolve()
RAW = Path(os.environ.get("VQA_RAW_ROOT", VQA_DATA / "raw")).resolve()
VENDOR = Path(os.environ.get("VQA_VENDOR_ROOT", ROOT / "vendor")).resolve()
sys.path[:0] = [str(VENDOR / "python"), str(VENDOR / "CLIP-main"), str(ROOT / "scripts")]
import clip
from prepare_data import joined_rows

CLIP_SHA = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
FEATURE_SCALE = math.sqrt(512)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class AnswerHead(nn.Module):
    def __init__(self, classes: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2048, 512), nn.ReLU(),
                                 nn.Dropout(0.2), nn.Linear(512, classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ImageDataset(Dataset):
    def __init__(self, root: Path, names: list[str], preprocess):
        self.root, self.names, self.preprocess = root, names, preprocess

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int):
        name = self.names[index]
        with Image.open(self.root / name) as picture:
            return name, self.preprocess(picture.convert("RGB"))


def image_features(model, preprocess, image_root: Path,
                   names: list[str]) -> dict[str, torch.Tensor]:
    loader = DataLoader(ImageDataset(image_root, names, preprocess), batch_size=64,
                        shuffle=False, num_workers=0)
    result = {}
    with torch.inference_mode():
        for batch_names, pixels in loader:
            vectors = (F.normalize(model.encode_image(pixels.to(DEVICE)).float(), dim=-1)
                       * FEATURE_SCALE).cpu()
            result.update(zip(batch_names, vectors))
    return result


def question_features(model, rows: list[dict]) -> dict:
    result = {}
    with torch.inference_mode():
        for offset in range(0, len(rows), 128):
            batch = rows[offset:offset + 128]
            tokens = clip.tokenize([row["question"] for row in batch],
                                   truncate=True).to(DEVICE)
            vectors = (F.normalize(model.encode_text(tokens).float(), dim=-1)
                       * FEATURE_SCALE).cpu()
            result.update((row["question_id"], vector)
                          for row, vector in zip(batch, vectors))
    return result


def predict(head: nn.Module, rows: list[dict], q_vectors: dict,
            v_vectors: dict, mode: str, temperature: float) -> list[tuple[int, float]]:
    head.eval()
    outputs = []
    with torch.inference_mode():
        for offset in range(0, len(rows), 512):
            batch = rows[offset:offset + 512]
            values = []
            for row in batch:
                q = q_vectors[row["question_id"]]
                if mode == "fusion":
                    v = v_vectors[row["image"]]
                    values.append(torch.cat((q, v, q * v, (q - v).abs())))
                else:
                    z = torch.zeros_like(q)
                    values.append(torch.cat((q, z, z, z)))
            probabilities = (head(torch.stack(values).to(DEVICE))
                             / temperature).softmax(1)
            confidence, index = probabilities.max(1)
            outputs.extend(zip(index.cpu().tolist(), confidence.cpu().tolist()))
    return outputs


def score(rows: list[dict], predictions: list[dict], mode: str,
          filtered: bool) -> dict:
    subset = [(row, prediction) for row, prediction in zip(rows, predictions)
              if not filtered or row["label_id"] >= 0]
    return {"exact_match": sum(item["models"][mode]["exact_match"]
                               for _, item in subset) / len(subset),
            "questions": len(subset)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("vqa", "gqa"))
    args = parser.parse_args()
    if DEVICE != "cuda":
        raise RuntimeError("Use the original GPU environment for this final evaluation")
    prefix = "scale4000" if args.dataset == "vqa" else "gqa"
    summary = read(RESULTS / f"{prefix}_summary.json")
    archived = read(RESULTS / f"{prefix}_predictions.json")
    checkpoints = {}
    for mode, path in (("text", RESULTS / f"{prefix}_text_head.pt"),
                       ("fusion", RESULTS / f"{prefix}_head.pt")):
        checkpoints[mode] = torch.load(path, map_location="cpu", weights_only=False)
    vocabulary = checkpoints["fusion"]["vocabulary"]
    assert vocabulary == checkpoints["text"]["vocabulary"]
    assert summary["selected_model"] == "fusion"
    assert checkpoints["fusion"]["selected_model"] == "fusion"
    assert checkpoints["text"]["verified_dev_predictions"] == summary["dev_filtered_questions"]
    for mode in ("text", "fusion"):
        assert abs(checkpoints[mode]["temperature"] - summary["temperatures"][mode]) < 1e-6

    weight_path = RAW / "ViT-B-32.pt"
    if hashlib.sha256(weight_path.read_bytes()).hexdigest() != CLIP_SHA:
        raise ValueError("CLIP checkpoint SHA256 mismatch")
    model, preprocess = clip.load(str(weight_path), device=DEVICE, jit=False)
    model = model.float().eval()
    heads = {}
    for mode in ("text", "fusion"):
        head = AnswerHead(len(vocabulary)).to(DEVICE).eval()
        head.load_state_dict(checkpoints[mode]["state_dict"])
        heads[mode] = head

    image_root = VQA_IMAGES if args.dataset == "vqa" else GQA_DATA / "images"
    preflight = random.Random(42).sample(archived, 24)
    q_vectors = question_features(model, preflight)
    v_vectors = image_features(model, preprocess, image_root,
                               sorted({row["image"] for row in preflight}))
    for mode in ("text", "fusion"):
        predictions = predict(heads[mode], preflight, q_vectors, v_vectors,
                              mode, checkpoints[mode]["temperature"])
        mismatch = sum(vocabulary[index] != row["models"][mode]["answer"]
                       for row, (index, _) in zip(preflight, predictions))
        if mismatch:
            raise ValueError(f"Archived {mode} preflight mismatch: {mismatch}/24")
    print("Archived development preflight: 24/24 predictions match in each group",
          flush=True)

    # Read held-out labels only after all checkpoint and pipeline checks pass.
    if args.dataset == "vqa":
        manifest_path = VQA_DATA / "manifest_top1000_test.json"
        manifest = read(manifest_path)
        test_ids = {row["image_id"] for row in manifest["rows"]}
        rows = [row for row in joined_rows("val") if row["image_id"] in test_ids]
        kind = "answer_type"
        dev_ids = {row["image_id"] for row in read(
            Path(os.environ.get("VQA_SCALE_ROOT", ROOT / "data"))
            / "manifest_top1000_dev.json")["rows"]}
    else:
        manifest_path = GQA_DATA / "manifest_gqa_test.json"
        manifest = read(manifest_path)
        rows = manifest["rows"]
        test_ids = {row["image_id"] for row in rows}
        kind = "question_type"
        dev_ids = {row["image_id"] for row in read(
            GQA_DATA / "manifest_gqa_dev.json")["rows"]}
    if len(test_ids) != 800 or test_ids & dev_ids:
        raise ValueError("Held-out image split is invalid")
    if manifest["vocabulary"] != vocabulary:
        raise ValueError("Held-out manifest vocabulary mismatch")
    answer_ids = {answer: index for index, answer in enumerate(vocabulary)}
    for row in rows:
        row["label_id"] = answer_ids.get(row["answer"], -1)
    if len({row["question_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate held-out question IDs")

    image_names = sorted({row["image"] for row in rows})
    if any(not (image_root / name).is_file() for name in image_names):
        raise FileNotFoundError("Download all held-out images before evaluation")
    v_vectors = image_features(model, preprocess, image_root, image_names)
    print("Encoded", len(v_vectors), "held-out images", flush=True)
    q_vectors = question_features(model, rows)
    print("Encoded", len(q_vectors), "held-out questions", flush=True)
    output = [{key: row[key] for key in ("question_id", "image_id", "image",
                                           "question", "answer", kind, "label_id")}
              for row in rows]
    for item in output:
        item["models"] = {}
    for mode in ("text", "fusion"):
        predictions = predict(heads[mode], rows, q_vectors, v_vectors,
                              mode, checkpoints[mode]["temperature"])
        for row, item, (index, confidence) in zip(rows, output, predictions):
            item["models"][mode] = {
                "answer": vocabulary[index], "confidence": round(confidence, 4),
                "exact_match": index == row["label_id"],
            }

    type_scores = {}
    for category in sorted({row[kind] for row in rows}):
        items = [item for item in output if item[kind] == category]
        type_scores[category] = {mode: {
            "exact_match": sum(item["models"][mode]["exact_match"] for item in items)
                           / len(items), "questions": len(items)}
            for mode in ("text", "fusion")}
    report = {
        "dataset": "VQA v2 internal held-out" if args.dataset == "vqa"
                   else "GQA balanced internal held-out",
        "selection_rule": "Frozen pretrained CLIP and fixed head checkpoints, no training or tuning on held-out data",
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "train_manifest_sha256": summary["train_manifest_sha256"],
        "development_manifest_sha256": summary["dev_manifest_sha256"],
        "archived_dev_preflight_matches_per_group": len(preflight),
        "selected_model": summary["selected_model"],
        "test_images": len(test_ids), "test_questions": len(rows),
        "test_filtered_questions": sum(row["label_id"] >= 0 for row in rows),
        "vocab_coverage": sum(row["label_id"] >= 0 for row in rows) / len(rows),
        "scores": {mode: {"filtered_test": score(rows, output, mode, True),
                           "unfiltered_test": score(rows, output, mode, False)}
                   for mode in ("text", "fusion")},
        "by_question_type": type_scores,
        "temperatures_from_development": {mode: checkpoints[mode]["temperature"]
                                          for mode in ("text", "fusion")},
        "metric_note": "Short-answer classification Exact Match; GQA has one reference answer, VQA v2's official VQA Accuracy is different",
    }
    stem = "vqa" if args.dataset == "vqa" else "gqa"
    (RESULTS / f"{stem}_final_test_predictions.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    (RESULTS / f"{stem}_final_test_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
