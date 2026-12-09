# %% [markdown]
# # v6: controlled question-guided patch pooling on VQA v2
#
# Four arms share frozen CLIP ViT-B/32, the same Top-1,000 vocabulary,
# 4,000-image/42,065-QA training subset, fresh classifier initialization,
# AdamW schedule, and image-level development split. We repeat seeds 42/43/44.
# The arms are global CLS, uniform 49-patch pooling, question-conditioned
# 49-patch pooling, and a matched-parameter control whose attention scorer
# receives an unrelated question. The fixed patch fraction (0.2) was set
# before any result from the newly frozen 700-image evaluation cohort was read.
#
# This notebook uses official VQA v2 train/val annotations and COCO 2014 images.
# The 700-image evaluation cohort excludes earlier train/development/test and
# pilot development/test images. It is an internal val2014 subset, not the
# official VQA test-dev leaderboard. Full CLIP fine-tuning is not attempted.

# %%
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import platform
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path.cwd().resolve()
assert (ROOT / "experiments" / "patch_attention" / "prepare_holdout.py").is_file()
DATA = Path(os.environ.get("VQA_DATA_ROOT", ROOT / "data")).resolve()
RAW = Path(os.environ.get("VQA_RAW_ROOT", DATA / "raw")).resolve()
IMAGES = Path(os.environ.get("VQA_IMAGE_ROOT", DATA / "images")).resolve()
VENDOR = Path(os.environ.get("VQA_VENDOR_ROOT", ROOT / "vendor")).resolve()
sys.path[:0] = [str(VENDOR / "python"), str(VENDOR / "CLIP-main"), str(ROOT / "scripts")]
import clip
from prepare_data import joined_rows

SOURCE_DIR = ROOT / "experiments" / "patch_attention"
RESULTS = ROOT / "results" / "patch_attention"
RESULTS.mkdir(parents=True, exist_ok=True)
SEEDS = (42, 43, 44)
MODES = ("global", "uniform", "attention", "shuffled")
EPOCHS = 16
BATCH_SIZE = 256
LEARNING_RATE = 8e-4
WEIGHT_DECAY = 0.01
PATCH_MIX = 0.2
SCALE = math.sqrt(512)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLIP_SHA = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
print("Device:", torch.cuda.get_device_name(0) if DEVICE == "cuda" else DEVICE)
print("Seeds:", SEEDS, "modes:", MODES)

# %% [markdown]
# ## 1. Frozen data, vocabulary, and image-level selection split
#
# The answer vocabulary comes only from the full official VQA v2 training
# annotations. The existing 4,000-image training manifest and 800-image
# development manifest are checked against their archived hashes. The same
# 600/200 image split used by v4 selects epochs and calibrates confidence.
# The independent evaluation-image IDs were frozen before this training run.

# %%
train_path = DATA / "manifest_top1000_4000.json"
dev_path = DATA / "manifest_top1000_dev.json"
train_manifest = json.loads(train_path.read_text(encoding="utf-8"))
dev_manifest = json.loads(dev_path.read_text(encoding="utf-8"))
holdout_path = SOURCE_DIR / "fresh_holdout_images.json"
holdout_manifest = json.loads(holdout_path.read_text(encoding="utf-8"))
old_summary = json.loads((ROOT / "results" / "scale4000_summary.json").read_text(encoding="utf-8"))
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert sha(train_path) == holdout_manifest["train_manifest_sha256"] == old_summary["train_manifest_sha256"]
assert sha(dev_path) == holdout_manifest["development_manifest_sha256"] == old_summary["dev_manifest_sha256"]
vocabulary = train_manifest["vocabulary"]
assert len(vocabulary) == 1000 and vocabulary == dev_manifest["vocabulary"]
answer_to_id = {answer: i for i, answer in enumerate(vocabulary)}
train_rows = train_manifest["rows"]
dev_rows = dev_manifest["rows"]  # Only in-vocabulary, with ten human answers.
train_ids = {row["image_id"] for row in train_rows}
dev_ids = sorted({row["image_id"] for row in dev_rows})
holdout_ids = set(holdout_manifest["image_ids"])
assert len(train_rows) == 42065 and len(train_ids) == 4000
assert len(dev_rows) == 8083 and len(dev_ids) == 800
assert len(holdout_ids) == 700
assert train_ids.isdisjoint(set(dev_ids) | holdout_ids) and not (set(dev_ids) & holdout_ids)
assert all(row["label_id"] == answer_to_id[row["answer"]] for row in train_rows + dev_rows)
split_ids = dev_ids.copy()
random.Random(143).shuffle(split_ids)
selection_ids, calibration_ids = set(split_ids[:600]), set(split_ids[600:])
select_indices = [i for i, row in enumerate(dev_rows) if row["image_id"] in selection_ids]
calibration_indices = [i for i, row in enumerate(dev_rows) if row["image_id"] in calibration_ids]
assert (len(select_indices), len(calibration_indices)) == (6128, 1955)
print(f"Train {len(train_rows)} QA / {len(train_ids)} images; dev {len(dev_rows)} in-vocab QA / {len(dev_ids)} images")
print(f"Selection {len(select_indices)} QA / 600 images; calibration {len(calibration_indices)} QA / 200 images")
print(f"Frozen fresh holdout: {len(holdout_ids)} images; IDs fixed before model training")

# %% [markdown]
# ## 2. Frozen CLIP global and patch representations
#
# CLIP ViT-B/32 receives 224×224 pixels and yields 49 contextual patch tokens
# plus a CLS token. After the visual transformer's final LayerNorm and 768→512
# projection, each patch is L2-normalized and scaled by sqrt(512). The cached
# original image CLS and text embeddings use the same normalization/scale.
# No CLIP parameter receives a gradient. Cache files are ignored by Git.

# %%
weight_path = RAW / "ViT-B-32.pt"
assert sha(weight_path) == CLIP_SHA
global_cache = ROOT / "results" / "scale4000_features_ebb2392c17d1.pt"
features = torch.load(global_cache, map_location="cpu", weights_only=True)
image_names = sorted({row["image"] for row in train_rows + dev_rows})
assert len(image_names) == 4800 and set(image_names) == set(features["images"])
patch_path = RESULTS / "patch_features.pt"

class ImageDataset(Dataset):
    def __init__(self, names, preprocess):
        self.names, self.preprocess = names, preprocess
    def __len__(self):
        return len(self.names)
    def __getitem__(self, index):
        name = self.names[index]
        with Image.open(IMAGES / name) as image:
            return name, self.preprocess(image.convert("RGB"))

def visual_tokens(visual, pixels):
    x = visual.conv1(pixels)
    x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
    cls = visual.class_embedding.to(x.dtype).expand(x.shape[0], 1, -1)
    x = torch.cat((cls, x), dim=1)
    x = visual.ln_pre(x + visual.positional_embedding.to(x.dtype))
    x = visual.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
    return visual.ln_post(x) @ visual.proj

if patch_path.is_file():
    patch_record = torch.load(patch_path, map_location="cpu", weights_only=True)
    assert patch_record["names"] == image_names
    assert patch_record["clip_sha256"] == CLIP_SHA
    patch_cpu = patch_record["patches"]
    print("Reused frozen patch cache")
else:
    clip_model, preprocess = clip.load(str(weight_path), device=DEVICE, jit=False)
    clip_model = clip_model.float().eval()
    for parameter in clip_model.parameters():
        parameter.requires_grad_(False)
    loader = DataLoader(ImageDataset(image_names, preprocess), batch_size=48,
                        shuffle=False, num_workers=0)
    chunks = []
    start = time.perf_counter()
    with torch.inference_mode():
        for names, pixels in loader:
            pixels = pixels.to(DEVICE)
            tokens = visual_tokens(clip_model.visual, pixels).float()
            if not chunks:
                error = float((tokens[:, 0] - clip_model.encode_image(pixels).float()).abs().max())
                assert error < 2e-4, error
            chunks.append((F.normalize(tokens[:, 1:], dim=-1) * SCALE).cpu().half())
    patch_cpu = torch.cat(chunks)
    assert patch_cpu.shape == (4800, 49, 512)
    torch.save({"names": image_names, "patches": patch_cpu,
                "clip_sha256": CLIP_SHA}, patch_path)
    print(f"Extracted 4,800 images in {time.perf_counter() - start:.1f}s")
    del clip_model, chunks
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
assert patch_cpu.shape == (4800, 49, 512)
print("Patch bank:", tuple(patch_cpu.shape), str(patch_cpu.dtype))

# %% [markdown]
# ## 3. Four controlled model arms
#
# Global: v=g. Uniform: v=0.8g+0.2 mean(p_i). Attention: replace the uniform
# mean with softmax((W_q q)·(W_p p_i)/sqrt(128)) weighted pooling. Shuffled:
# the exact same attention network, but its scorer receives a fixed unrelated
# training question vector; the classifier still receives the true question.
# This negative control matches attention's trainable parameter count while
# removing the correct question-to-patch correspondence.
# All heads are freshly and identically initialized within each seed.

# %%
all_rows = train_rows + dev_rows
train_len = len(train_rows)
image_to_idx = {name: i for i, name in enumerate(image_names)}
question_bank = torch.stack([features["questions"][row["question_id"]]
                             for row in all_rows]).to(DEVICE)
global_bank = torch.stack([features["images"][name] for name in image_names]).to(DEVICE)
patch_bank = patch_cpu.to(DEVICE, dtype=torch.float32)
image_idx = torch.tensor([image_to_idx[row["image"]] for row in all_rows], device=DEVICE)
labels = torch.tensor([row["label_id"] for row in all_rows], device=DEVICE)
del features, patch_cpu

donor_rng = np.random.default_rng(20261209)
train_donors = donor_rng.permutation(train_len)
for i, donor in enumerate(train_donors):
    while train_rows[int(donor)]["image_id"] == train_rows[i]["image_id"]:
        donor = (int(donor) + 1) % train_len
    train_donors[i] = donor
dev_donors = donor_rng.integers(0, train_len, len(dev_rows))
donor_idx = torch.tensor(np.concatenate((train_donors, dev_donors)), device=DEVICE)
assert all(train_rows[int(donor)]["image_id"] != train_rows[i]["image_id"]
           for i, donor in enumerate(train_donors))

class PatchFusion(nn.Module):
    def __init__(self, mode):
        super().__init__()
        assert mode in MODES
        self.mode = mode
        # Build the head first so same-seed heads have identical initial weights.
        self.head = nn.Sequential(nn.Linear(2048, 512), nn.ReLU(),
                                  nn.Dropout(.2), nn.Linear(512, len(vocabulary)))
        if mode in ("attention", "shuffled"):
            self.q_proj = nn.Linear(512, 128, bias=False)
            self.p_proj = nn.Linear(512, 128, bias=False)
            nn.init.normal_(self.q_proj.weight, std=.01)
            nn.init.normal_(self.p_proj.weight, std=.01)

    def forward(self, q, global_v, patches, attention_q=None, return_weights=False):
        if self.mode == "global":
            v = global_v
            weights = None
        else:
            if self.mode == "uniform":
                weights = torch.full((len(q), 49), 1 / 49, device=q.device, dtype=q.dtype)
            else:
                query = q if attention_q is None else attention_q
                scores = torch.bmm(self.p_proj(patches),
                                   self.q_proj(query).unsqueeze(2)).squeeze(2)
                weights = (scores / math.sqrt(128)).softmax(1)
            attended = torch.bmm(weights.unsqueeze(1), patches).squeeze(1)
            v = (1 - PATCH_MIX) * global_v + PATCH_MIX * attended
        fusion = torch.cat((q, v, q * v, (q - v).abs()), dim=1)
        logits = self.head(fusion)
        return (logits, weights) if return_weights else logits

trainable_params = {}
for mode in MODES:
    torch.manual_seed(42 + 11)
    candidate = PatchFusion(mode)
    trainable_params[mode] = sum(p.numel() for p in candidate.parameters())
print("Trainable parameters:", trainable_params)
assert trainable_params["attention"] == trainable_params["shuffled"]

# %% [markdown]
# ## 4. Matched optimization, three seeds, fixed epoch-selection rule
#
# All four arms use AdamW lr=8e-4, weight decay=0.01, batch 256, 16 epochs,
# cross-entropy against the official majority short answer, and identical
# per-seed batch order/dropout seed. Epoch is chosen by in-vocabulary Exact
# Match on the same 600 development images. The 200-image calibration group
# does not choose any model or mixing coefficient.

# %%
select_global_idx = torch.tensor([train_len + i for i in select_indices], device=DEVICE)
calibration_global_idx = torch.tensor([train_len + i for i in calibration_indices], device=DEVICE)
dev_global_idx = torch.arange(train_len, len(all_rows), device=DEVICE)

@torch.inference_mode()
def predict_logits(model, indices, qbank, gbank, pbank, image_indices,
                   donor_bank=None, donor_indices=None, return_weights=False):
    model.eval()
    outputs, attention = [], []
    for chunk in indices.split(512):
        image = image_indices[chunk]
        query = qbank[chunk]
        donor = (donor_bank[donor_indices[chunk]]
                 if model.mode == "shuffled" else None)
        result = model(query, gbank[image], pbank[image], donor,
                       return_weights=return_weights)
        if return_weights:
            logits, weights = result
            attention.append(weights.cpu())
        else:
            logits = result
        outputs.append(logits.cpu())
    return (torch.cat(outputs), torch.cat(attention)) if return_weights else torch.cat(outputs)

def train_one(seed, mode):
    torch.manual_seed(seed + 11)
    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(seed + 11)
    model = PatchFusion(mode).to(DEVICE)
    torch.manual_seed(seed + 1000)
    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(seed + 1000)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                  weight_decay=WEIGHT_DECAY)
    shuffle_generator = torch.Generator().manual_seed(seed + 701)
    select_truth = labels[select_global_idx].cpu()
    best_accuracy, best_epoch, best_state = -1., 0, None
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        permutation = torch.randperm(train_len, generator=shuffle_generator)
        total_loss = 0.
        for part in permutation.split(BATCH_SIZE):
            part = part.to(DEVICE)
            image = image_idx[part]
            q = question_bank[part]
            donor_q = question_bank[donor_idx[part]] if mode == "shuffled" else None
            optimizer.zero_grad(set_to_none=True)
            output = model(q, global_bank[image], patch_bank[image], donor_q)
            loss = F.cross_entropy(output, labels[part])
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(part)
        selected = predict_logits(model, select_global_idx, question_bank,
                                  global_bank, patch_bank, image_idx,
                                  question_bank, donor_idx).argmax(1)
        accuracy = float((selected == select_truth).float().mean())
        history.append({"epoch": epoch, "train_loss": total_loss / train_len,
                        "selection_exact_match": accuracy})
        if accuracy > best_accuracy:
            best_accuracy, best_epoch = accuracy, epoch
            best_state = copy.deepcopy({key: value.cpu()
                                        for key, value in model.state_dict().items()})
        print(f"seed={seed} {mode:9s} epoch={epoch:02d} "
              f"loss={total_loss / train_len:.4f} selection={accuracy:.4f}", flush=True)
    model.load_state_dict(best_state)
    torch.save({"mode": mode, "seed": seed, "state_dict": best_state,
                "best_epoch": best_epoch, "vocabulary": vocabulary,
                "patch_mix": PATCH_MIX}, RESULTS / f"head_{mode}_{seed}.pt")
    return model, history, best_epoch

models, histories, selected_epochs = {}, {}, {}
for seed in SEEDS:
    models[seed], histories[seed], selected_epochs[seed] = {}, {}, {}
    for mode in MODES:
        models[seed][mode], histories[seed][mode], selected_epochs[seed][mode] = train_one(seed, mode)
print("Selected epochs:", json.dumps(selected_epochs, ensure_ascii=False))

# %% [markdown]
# ## 5. Development diagnostics and confidence calibration
#
# The 200-image development subset is used only after epoch selection to fit
# one softmax temperature per saved arm/seed. Temperatures do not change argmax
# accuracy. Seed 42 supplies intentionally selected same-image HTML examples;
# those cards are illustrative, never a random accuracy sample.

# %%
def normalize_answer(value):
    value = value.lower().strip().replace("\n", " ").replace("\t", " ")
    value = re.sub(r"(?<=\d),(?=\d)", "", value)
    value = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", value)
    value = re.sub(r"[^\w\s':.]", " ", value)
    numbers = {"none":"0","zero":"0","one":"1","two":"2","three":"3",
               "four":"4","five":"5","six":"6","seven":"7","eight":"8",
               "nine":"9","ten":"10"}
    contractions = {"dont":"don't","cant":"can't","wont":"won't",
                    "isnt":"isn't","arent":"aren't","doesnt":"doesn't"}
    return " ".join(contractions.get(numbers.get(w, w), numbers.get(w, w))
                    for w in value.split() if w not in {"a", "an", "the"})

normalized_vocabulary = [normalize_answer(answer) for answer in vocabulary]
def vqa_style_score(answer_id, human_answers):
    normalized = normalized_vocabulary[int(answer_id)]
    counts = Counter(normalize_answer(answer) for answer in human_answers)
    k, n = counts[normalized], len(human_answers)
    return (k * min((k - 1) / 3, 1) + (n - k) * min(k / 3, 1)) / n

def fit_temperature(logits, truth):
    logits, truth = logits.to(DEVICE), truth.to(DEVICE)
    log_temperature = nn.Parameter(torch.zeros((), device=DEVICE))
    optimizer = torch.optim.LBFGS([log_temperature], lr=.1, max_iter=45)
    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / log_temperature.exp(), truth)
        loss.backward()
        return loss
    optimizer.step(closure)
    return float(log_temperature.detach().exp().clamp(.05, 20.))

dev_logits, dev_metrics, temperatures = {}, {}, {}
calibration_truth = labels[calibration_global_idx].cpu()
for seed in SEEDS:
    dev_logits[seed], dev_metrics[seed], temperatures[seed] = {}, {}, {}
    for mode in MODES:
        logits = predict_logits(models[seed][mode], dev_global_idx, question_bank,
                                global_bank, patch_bank, image_idx,
                                question_bank, donor_idx)
        dev_logits[seed][mode] = logits
        prediction = logits.argmax(1).numpy()
        dev_metrics[seed][mode] = {}
        for split, indices in (("selection", select_indices),
                               ("calibration", calibration_indices)):
            dev_metrics[seed][mode][split] = {
                "questions": len(indices),
                "exact_match": float(np.mean([prediction[i] == dev_rows[i]["label_id"]
                                               for i in indices])),
                "vqa_style": float(np.mean([vqa_style_score(prediction[i],
                                                             dev_rows[i]["human_answers"])
                                             for i in indices])),
            }
        temperatures[seed][mode] = fit_temperature(logits[calibration_indices],
                                                   calibration_truth)
print("Development calibration metrics:", json.dumps(
    {str(seed): {mode: dev_metrics[seed][mode]["calibration"]["vqa_style"]
                 for mode in MODES} for seed in SEEDS}, indent=2))

example_seed = SEEDS[0]
_, calibration_weights = predict_logits(models[example_seed]["attention"],
                                        calibration_global_idx, question_bank,
                                        global_bank, patch_bank, image_idx,
                                        question_bank, donor_idx,
                                        return_weights=True)
weights_by_dev_index = {dev_index: calibration_weights[pos].numpy()
                        for pos, dev_index in enumerate(calibration_indices)}
indices_by_image = defaultdict(list)
for index in calibration_indices:
    indices_by_image[dev_rows[index]["image_id"]].append(index)
pair_rank = []
for image_id, indices in indices_by_image.items():
    if len(indices) < 2:
        continue
    weights = np.stack([weights_by_dev_index[i] for i in indices])
    distances = np.abs(weights[:, None] - weights[None, :]).sum(axis=2)
    a, b = np.unravel_index(distances.argmax(), distances.shape)
    pair_rank.append((float(distances[a, b]), indices[a], indices[b]))
pair_rank.sort(reverse=True)
assert len(pair_rank) >= 3
example_indices = list(dict.fromkeys(i for _, a, b in pair_rank[:3] for i in (a, b)))
examples = []
for index in example_indices:
    row = dev_rows[index]
    record = {"question_id": row["question_id"], "image_id": row["image_id"],
              "image_url": f"https://images.cocodataset.org/{row['image']}",
              "question": row["question"], "answer": row["answer"],
              "answer_type": row["answer_type"],
              "attention_weights": weights_by_dev_index[index].round(6).tolist(),
              "models": {}}
    for mode in MODES:
        logits = dev_logits[example_seed][mode][index]
        probabilities = (logits / temperatures[example_seed][mode]).softmax(0)
        pred = int(logits.argmax())
        record["models"][mode] = {"answer": vocabulary[pred],
                                   "confidence": round(float(probabilities[pred]), 4),
                                   "exact_match": bool(pred == row["label_id"])}
    examples.append(record)
print("Illustrative same-image development pairs:", len(examples))

# %% [markdown]
# ## 6. New frozen 700-image evaluation cohort
#
# All model weights, epochs, seeds, and the patch fraction are fixed above.
# We now read the new cohort's labels and extract its image/question features.
# None of the old 800-image internal test labels is used in this experiment.

# %%
official_val = joined_rows("val")
evaluation_rows = [row for row in official_val if row["image_id"] in holdout_ids]
for row in evaluation_rows:
    row["label_id"] = answer_to_id.get(row["answer"], -1)
assert len(evaluation_rows) == holdout_manifest["selected_total_questions"]
assert sum(row["label_id"] >= 0 for row in evaluation_rows) == holdout_manifest["selected_in_vocabulary_questions"]
assert len({row["question_id"] for row in evaluation_rows}) == len(evaluation_rows)
evaluation_names = sorted({row["image"] for row in evaluation_rows})
assert len(evaluation_names) == 700
assert all((IMAGES / name).is_file() for name in evaluation_names)
feature_path = RESULTS / "fresh_features.pt"
if feature_path.is_file():
    fresh_features = torch.load(feature_path, map_location="cpu", weights_only=True)
    assert fresh_features["names"] == evaluation_names
    assert fresh_features["question_ids"] == [row["question_id"] for row in evaluation_rows]
    assert fresh_features["clip_sha256"] == CLIP_SHA
    print("Reused fresh-cohort feature cache")
else:
    clip_model, preprocess = clip.load(str(weight_path), device=DEVICE, jit=False)
    clip_model = clip_model.float().eval()
    for parameter in clip_model.parameters():
        parameter.requires_grad_(False)
    loader = DataLoader(ImageDataset(evaluation_names, preprocess), batch_size=48,
                        shuffle=False, num_workers=0)
    global_chunks, patch_chunks, question_chunks = [], [], []
    start = time.perf_counter()
    with torch.inference_mode():
        for names, pixels in loader:
            pixels = pixels.to(DEVICE)
            tokens = visual_tokens(clip_model.visual, pixels).float()
            official = clip_model.encode_image(pixels).float()
            assert float((tokens[:, 0] - official).abs().max()) < 2e-4
            global_chunks.append((F.normalize(official, dim=-1) * SCALE).cpu())
            patch_chunks.append((F.normalize(tokens[:, 1:], dim=-1) * SCALE).cpu().half())
        for offset in range(0, len(evaluation_rows), 128):
            batch = evaluation_rows[offset:offset + 128]
            tokens = clip.tokenize([row["question"] for row in batch], truncate=True).to(DEVICE)
            question_chunks.append((F.normalize(clip_model.encode_text(tokens).float(),
                                                dim=-1) * SCALE).cpu())
    fresh_features = {"names": evaluation_names,
                      "question_ids": [row["question_id"] for row in evaluation_rows],
                      "global": torch.cat(global_chunks),
                      "patches": torch.cat(patch_chunks),
                      "questions": torch.cat(question_chunks),
                      "clip_sha256": CLIP_SHA}
    torch.save(fresh_features, feature_path)
    print(f"Encoded fresh cohort in {time.perf_counter() - start:.1f}s")
    del clip_model, global_chunks, patch_chunks, question_chunks
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
assert fresh_features["patches"].shape == (700, 49, 512)
assert fresh_features["questions"].shape == (len(evaluation_rows), 512)
print(f"Fresh cohort: {len(evaluation_rows)} questions, "
      f"{sum(row['label_id'] >= 0 for row in evaluation_rows)} in vocabulary")

# %% [markdown]
# ## 7. Predeclared metrics, three-seed mean, image-cluster paired intervals
#
# Primary metric: ten-answer VQA-style agreement on every fresh-cohort QA.
# Secondary: majority-answer Exact Match on in-vocabulary questions.
# Per-question scores are averaged across the three fixed seeds, then 10,000
# paired bootstrap samples resample whole images. Intervals describe image
# sampling for these three fixed seeds; seed-specific scores are also retained.
# No arm or seed is selected using the fresh cohort.

# %%
evaluation_image_to_idx = {name: i for i, name in enumerate(evaluation_names)}
eval_q = fresh_features["questions"].to(DEVICE)
eval_global = fresh_features["global"].to(DEVICE)
eval_patches = fresh_features["patches"].to(DEVICE, dtype=torch.float32)
eval_image_idx = torch.tensor([evaluation_image_to_idx[row["image"]]
                               for row in evaluation_rows], device=DEVICE)
evaluation_indices = torch.arange(len(evaluation_rows), device=DEVICE)
eval_donor_np = np.array([
    int.from_bytes(hashlib.sha256(str(row["question_id"]).encode()).digest()[:8],
                   "little") % train_len for row in evaluation_rows], dtype=np.int64)
eval_donor_idx = torch.tensor(eval_donor_np, device=DEVICE)
predictions = {}
for seed in SEEDS:
    predictions[seed] = {}
    for mode in MODES:
        logits = predict_logits(models[seed][mode], evaluation_indices,
                                eval_q, eval_global, eval_patches, eval_image_idx,
                                question_bank, eval_donor_idx)
        predictions[seed][mode] = logits.argmax(1).numpy().astype(np.int32)

ground_truth = np.array([row["label_id"] for row in evaluation_rows])
filtered_mask = ground_truth >= 0
all_mask = np.ones(len(evaluation_rows), dtype=bool)
human_counts = [Counter(normalize_answer(answer) for answer in row["human_answers"])
                for row in evaluation_rows]
def score_from_count(predicted_id, counts):
    n = sum(counts.values())
    k = counts[normalized_vocabulary[int(predicted_id)]]
    return (k * min((k - 1) / 3, 1) + (n - k) * min(k / 3, 1)) / n

soft_scores, exact_scores, seed_metrics = {}, {}, {}
for seed in SEEDS:
    soft_scores[seed], exact_scores[seed], seed_metrics[seed] = {}, {}, {}
    for mode in MODES:
        pred = predictions[seed][mode]
        soft = np.array([score_from_count(p, counts)
                         for p, counts in zip(pred, human_counts)], dtype=np.float64)
        exact = (pred == ground_truth).astype(np.float64)
        soft_scores[seed][mode], exact_scores[seed][mode] = soft, exact
        seed_metrics[seed][mode] = {
            "all_vqa_style": float(soft.mean()),
            "all_exact_match": float(exact.mean()),
            "filtered_exact_match": float(exact[filtered_mask].mean()),
            "filtered_vqa_style": float(soft[filtered_mask].mean()),
        }

mean_soft = {mode: np.stack([soft_scores[seed][mode] for seed in SEEDS]).mean(0)
             for mode in MODES}
mean_exact = {mode: np.stack([exact_scores[seed][mode] for seed in SEEDS]).mean(0)
              for mode in MODES}
mean_metrics = {mode: {
    "all_vqa_style": float(mean_soft[mode].mean()),
    "all_exact_match": float(mean_exact[mode].mean()),
    "filtered_exact_match": float(mean_exact[mode][filtered_mask].mean()),
    "filtered_vqa_style": float(mean_soft[mode][filtered_mask].mean()),
} for mode in MODES}

def image_bootstrap(a, b, mask, repeats=10000):
    groups = defaultdict(list)
    for index in np.flatnonzero(mask):
        groups[evaluation_rows[index]["image_id"]].append(index)
    groups = list(groups.values())
    delta = np.array([sum(a[i] - b[i] for i in indices) for indices in groups])
    count = np.array([len(indices) for indices in groups])
    generator = np.random.default_rng(20261210)
    samples = generator.integers(0, len(groups), (repeats, len(groups)))
    boot = delta[samples].sum(1) / count[samples].sum(1)
    return {"difference": float(delta.sum() / count.sum()),
            "ci95": np.quantile(boot, [.025, .975]).tolist(),
            "images": len(groups), "questions": int(count.sum()),
            "bootstrap_repeats": repeats, "resampling_unit": "image"}

paired = {}
for key, a, b in (("uniform_minus_global", "uniform", "global"),
                  ("attention_minus_uniform", "attention", "uniform"),
                  ("attention_minus_shuffled", "attention", "shuffled"),
                  ("attention_minus_global", "attention", "global")):
    per_seed = {str(seed): float(soft_scores[seed][a].mean() - soft_scores[seed][b].mean())
                for seed in SEEDS}
    paired[key] = {
        "all_vqa_style": image_bootstrap(mean_soft[a], mean_soft[b], all_mask),
        "filtered_exact_match": image_bootstrap(mean_exact[a], mean_exact[b], filtered_mask),
        "per_seed_all_vqa_style_differences": per_seed,
    }

by_type = {}
for kind in ("yes/no", "number", "other"):
    indices = np.array([row["answer_type"] == kind for row in evaluation_rows])
    by_type[kind] = {mode: {"questions": int(indices.sum()),
                           "all_vqa_style": float(mean_soft[mode][indices].mean()),
                           "all_exact_match": float(mean_exact[mode][indices].mean())}
                     for mode in MODES}
print("Three-seed mean scores:", json.dumps(mean_metrics, ensure_ascii=False, indent=2))
print("Paired comparisons:", json.dumps(paired, ensure_ascii=False, indent=2))
print("By answer type:", json.dumps(by_type, ensure_ascii=False, indent=2))

# %% [markdown]
# ## 8. Save auditable results and figures
#
# Model checkpoints and feature tensors stay local and are ignored by Git.
# The repository stores this executed notebook, fixed evaluation IDs, source,
# aggregate scores, per-seed histories, per-question answer IDs, figures, and
# a few explicitly selected development examples for the separate HTML view.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.7))
colors = {"global":"#5979aa", "uniform":"#18a1a7",
          "attention":"#dc6c43", "shuffled":"#8b78aa"}
for mode in MODES:
    epochs = np.arange(1, EPOCHS + 1)
    mean_loss = np.mean([[h["train_loss"] for h in histories[seed][mode]]
                         for seed in SEEDS], axis=0)
    mean_selection = np.mean([[h["selection_exact_match"]
                               for h in histories[seed][mode]]
                              for seed in SEEDS], axis=0)
    axes[0].plot(epochs, mean_loss, color=colors[mode], label=mode)
    axes[1].plot(epochs, mean_selection, color=colors[mode], label=mode)
for axis in axes:
    axis.grid(alpha=.2)
    axis.legend(fontsize=8)
axes[0].set(xlabel="Epoch", ylabel="Cross-entropy", title="Training loss (3-seed mean)")
axes[1].set(xlabel="Epoch", ylabel="Exact Match",
            title="600-image model-selection split (3-seed mean)")
fig.tight_layout()
fig.savefig(RESULTS / "training_curves.png", dpi=150)
plt.close(fig)

fig, axis = plt.subplots(figsize=(8, 4))
types = list(by_type)
x = np.arange(len(types))
for position, mode in enumerate(MODES):
    axis.bar(x + (position - 1.5) * .2,
             [by_type[kind][mode]["all_vqa_style"] for kind in types],
             .18, label=mode, color=colors[mode])
axis.set_xticks(x, types)
axis.set_ylim(0, 1)
axis.set_ylabel("VQA-style on new 700-image cohort")
axis.legend(fontsize=8)
fig.tight_layout()
fig.savefig(RESULTS / "by_answer_type.png", dpi=150)
plt.close(fig)

summary = {
    "task": "VQA v2 question-guided CLIP patch pooling, controlled four-arm three-seed study",
    "source": "Official VQA v2 train/val annotations and COCO 2014 images",
    "train_manifest_sha256": sha(train_path),
    "development_manifest_sha256": sha(dev_path),
    "fresh_holdout_manifest_sha256": sha(holdout_path),
    "clip_weight_sha256": CLIP_SHA,
    "training_seeds": SEEDS, "modes": MODES,
    "epochs": EPOCHS, "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
    "patch_mix": PATCH_MIX, "attention_width": 128,
    "train_images": len(train_ids), "train_questions": len(train_rows),
    "selection_images": len(selection_ids), "selection_questions": len(select_indices),
    "calibration_images": len(calibration_ids), "calibration_questions": len(calibration_indices),
    "fresh_evaluation_images": len(holdout_ids),
    "fresh_evaluation_all_questions": len(evaluation_rows),
    "fresh_evaluation_in_vocabulary_questions": int(filtered_mask.sum()),
    "trainable_parameters": trainable_params,
    "selected_epochs": selected_epochs,
    "development_metrics": dev_metrics,
    "temperatures": temperatures,
    "per_seed_fresh_scores": seed_metrics,
    "mean_fresh_scores": mean_metrics,
    "paired_comparisons": paired,
    "fresh_by_answer_type": by_type,
    "evaluation_protocol": "Freeze 700 new image IDs before training; train four arms from identical per-seed head initializations and budgets; choose epochs on 600 old development images; fit temperature on another 200 development images; report all three seeds on fresh cohort without selecting a winner; paired bootstrap resamples images on seed-averaged question scores",
    "primary_metric": "VQA-style ten-annotator agreement on all fresh-cohort questions",
    "secondary_metric": "Exact Match on in-vocabulary fresh-cohort questions",
    "oov_policy": "Training drops OOV majority answers; full-cohort Exact Match counts OOV as wrong; VQA-style permits partial credit if an in-vocabulary predicted answer agrees with some annotators",
    "shuffled_attention_control": "Attention receives a fixed unrelated training question; classifier receives the true question; same parameter count as question-conditioned attention",
    "statistical_limit": "Paired image-bootstrap intervals condition on the three fixed training seeds and sampled local-image cohort; they do not measure population or training-seed uncertainty",
    "benchmark_limit": "Internal labeled COCO val2014 subset, not official EvalAI test-dev",
    "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else DEVICE,
    "python": platform.python_version(), "torch": torch.__version__,
}
(RESULTS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
(RESULTS / "histories.json").write_text(json.dumps(histories, ensure_ascii=False) + "\n",
                                        encoding="utf-8")
(RESULTS / "examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
prediction_rows = [
    {"question_id": row["question_id"], "image_id": row["image_id"],
     "answer": row["answer"], "label_id": row["label_id"],
     "answer_type": row["answer_type"],
     "prediction_ids": {str(seed): {mode: int(predictions[seed][mode][i])
                                   for mode in MODES} for seed in SEEDS}}
    for i, row in enumerate(evaluation_rows)
]
(RESULTS / "predictions.json").write_text(json.dumps(prediction_rows, ensure_ascii=False,
                                                     separators=(",", ":")) + "\n",
                                          encoding="utf-8")
print("Saved summary, 3-seed histories, all fresh-cohort prediction IDs, figures, and HTML examples")
