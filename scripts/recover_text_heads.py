"""Reproduce the archived text controls and verify every dev prediction.

The historical notebooks saved only the chosen fusion checkpoint. This script
replays their frozen-feature text-head training exactly and saves a checkpoint
only when its epoch and all development predictions match the archived run.
It never reads a test manifest or test labels.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SEED = 42
EPOCHS = 16
BATCH_SIZE = 256
CLIP_SHA = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class AnswerHead(nn.Module):
    def __init__(self, classes: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2048, 512), nn.ReLU(),
                                 nn.Dropout(0.2), nn.Linear(512, classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("vqa", "gqa"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Reproduce the original CUDA run on the same GPU")

    if args.dataset == "vqa":
        data = Path(os.environ.get("VQA_SCALE_ROOT", ROOT / "data")).resolve()
        prefix = "scale4000"
        train_path = data / "manifest_top1000_4000.json"
        dev_path = data / "manifest_top1000_dev.json"
    else:
        data = Path(os.environ.get("VQA_GQA_ROOT", ROOT / "data" / "gqa")).resolve()
        prefix = "gqa"
        train_path = data / "manifest_gqa_train.json"
        dev_path = data / "manifest_gqa_dev.json"

    summary = read(RESULTS / f"{prefix}_summary.json")
    train, dev = read(train_path), read(dev_path)
    if digest(train_path) != summary["train_manifest_sha256"] or \
       digest(dev_path) != summary["dev_manifest_sha256"]:
        raise ValueError("Manifest SHA256 differs from the archived experiment")
    vocabulary = train["vocabulary"]
    if len(vocabulary) != 1000 or vocabulary != dev["vocabulary"]:
        raise ValueError("Vocabulary mismatch")

    cache_hash = hashlib.sha256(train_path.read_bytes() + dev_path.read_bytes()
                                + CLIP_SHA.encode()).hexdigest()[:12]
    cache = RESULTS / f"{prefix}_features_{cache_hash}.pt"
    features = torch.load(cache, map_location="cpu", weights_only=True)
    train_rows = train["rows"]
    dev_rows = dev["rows"]
    dev_ids = sorted({row["image_id"] for row in dev_rows})
    random.Random(SEED + 101).shuffle(dev_ids)
    selected_ids = set(dev_ids[:600])
    selection_rows = [row for row in dev_rows if row["image_id"] in selected_ids
                      and row["label_id"] >= 0]

    def vectors(rows: list[dict]) -> torch.Tensor:
        output = []
        for row in rows:
            q = features["questions"][row["question_id"]]
            zeros = torch.zeros_like(q)
            output.append(torch.cat((q, zeros, zeros, zeros)))
        return torch.stack(output)

    x_train = vectors(train_rows)
    y_train = torch.tensor([row["label_id"] for row in train_rows], dtype=torch.long)
    x_select = vectors(selection_rows)
    y_select = torch.tensor([row["label_id"] for row in selection_rows], dtype=torch.long)
    torch.manual_seed(SEED + 11)
    head = AnswerHead(len(vocabulary)).cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=8e-4, weight_decay=0.01)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=BATCH_SIZE,
                        shuffle=True, generator=torch.Generator().manual_seed(SEED))

    best_accuracy, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, EPOCHS + 1):
        head.train()
        for x, y in loader:
            x, y = x.cuda(), y.cuda()
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(x), y)
            loss.backward()
            optimizer.step()
        head.eval()
        with torch.inference_mode():
            logits = torch.cat([head(batch.cuda()).cpu() for batch in x_select.split(512)])
        accuracy = (logits.argmax(1) == y_select).float().mean().item()
        print(args.dataset, "epoch", epoch, "selection", f"{accuracy:.5f}", flush=True)
        if accuracy > best_accuracy:
            best_accuracy, best_epoch = accuracy, epoch
            best_state = copy.deepcopy(head.state_dict())
    head.load_state_dict(best_state)
    if best_epoch != summary["best_epoch"]["text"]:
        raise ValueError(f"Archived epoch {summary['best_epoch']['text']}, reproduced {best_epoch}")

    archived = {row["question_id"]: row["models"]["text"]["answer"]
                for row in read(RESULTS / f"{prefix}_predictions.json")}
    check_rows = [row for row in dev_rows if row["label_id"] >= 0]
    x_check = vectors(check_rows)
    head.eval()
    with torch.inference_mode():
        predicted = torch.cat([head(batch.cuda()).argmax(1).cpu()
                               for batch in x_check.split(512)]).tolist()
    mismatches = sum(vocabulary[index] != archived[row["question_id"]]
                     for row, index in zip(check_rows, predicted))
    print(args.dataset, "archived in-vocabulary dev mismatches:", mismatches,
          "/", len(check_rows), flush=True)
    if mismatches:
        raise ValueError("Replayed text head differs from archived development predictions")

    target = RESULTS / f"{prefix}_text_head.pt"
    torch.save({"state_dict": head.state_dict(), "vocabulary": vocabulary,
                "selected_model": "text", "temperature": summary["temperatures"]["text"],
                "archived_epoch": best_epoch, "verified_dev_predictions": len(check_rows)},
               target)
    print("Saved", target, flush=True)


if __name__ == "__main__":
    main()
