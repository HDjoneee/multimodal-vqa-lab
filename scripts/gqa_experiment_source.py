# %% [markdown]
# # GQA balanced 小子集：仅文本与冻结 CLIP 图文对比
#
# 用 GQA 官方 balanced train 的高频 Top-1,000 短答案构造分类词表；训练图片与
# 开发图片按官方 train/val 分离。保持 VQA v4 的 CLIP、融合头、优化器和 16 轮设置。
# GQA 每题只有一个官方短答案，因此这里报告 Exact Match，不报告 VQA-style 分数。
# 官方来源：https://cs.stanford.edu/people/dorarad/gqa/download.html
# 图片来源：Visual Genome 原图，https://visualgenome.org/

# %%
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

ROOT = Path.cwd()
if not (ROOT / "scripts" / "prepare_gqa.py").is_file():
    ROOT = next((p for p in (ROOT, *ROOT.parents)
                 if (p / "scripts" / "prepare_gqa.py").is_file()), None)
if ROOT is None:
    raise FileNotFoundError("Run this Notebook from the repository root")
os.chdir(ROOT)
DATA = Path(os.environ.get("VQA_GQA_ROOT", ROOT / "data" / "gqa")).expanduser().resolve()
RAW = Path(os.environ.get("VQA_RAW_ROOT", ROOT / "data" / "raw")).expanduser().resolve()
VENDOR = Path(os.environ.get("VQA_VENDOR_ROOT", ROOT / "vendor")).expanduser().resolve()
sys.path[:0] = [str(VENDOR / "python"), str(VENDOR / "CLIP-main")]
import clip

SEED = 42
EPOCHS = 16
BATCH_SIZE = 256
FEATURE_SCALE = math.sqrt(512)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
random.seed(SEED)
torch.manual_seed(SEED)
if DEVICE == "cuda":
    torch.cuda.manual_seed_all(SEED)
print("Device:", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU")

# %% [markdown]
# ## 1. 数据、词表与图片级划分
#
# 答案词表只来自完整 GQA balanced train。训练集抽 4,000 张官方 train 图片；
# 开发集抽 800 张官方 val 图片，并按图片分成 600 张选模与 200 张置信度校准。
# 此处不读取保留的测试清单。词表外开发题仍计入未过滤 Exact Match。

# %%
train_path = DATA / "manifest_gqa_train.json"
dev_path = DATA / "manifest_gqa_dev.json"
train_manifest = json.loads(train_path.read_text(encoding="utf-8"))
dev_manifest = json.loads(dev_path.read_text(encoding="utf-8"))
vocabulary = train_manifest["vocabulary"]
assert len(vocabulary) == 1000 and vocabulary == dev_manifest["vocabulary"]
answer_to_id = {value: index for index, value in enumerate(vocabulary)}
train_rows = train_manifest["rows"]
dev_rows = dev_manifest["rows"]
train_ids = {row["image_id"] for row in train_rows}
dev_ids = sorted({row["image_id"] for row in dev_rows})
assert len(train_ids) == 4000 and len(dev_ids) == 800
assert not (train_ids & set(dev_ids))
assert all(row["label_id"] >= 0 for row in train_rows)
assert len({row["question_id"] for row in train_rows + dev_rows}) == len(train_rows + dev_rows)

split_ids = dev_ids.copy()
random.Random(SEED + 101).shuffle(split_ids)
selection_ids, calibration_ids = set(split_ids[:600]), set(split_ids[600:])
selection_rows = [row for row in dev_rows
                  if row["image_id"] in selection_ids and row["label_id"] >= 0]
calibration_rows = [row for row in dev_rows
                    if row["image_id"] in calibration_ids and row["label_id"] >= 0]
filtered_dev = [row for row in dev_rows if row["label_id"] >= 0]
seen_train = {row["label_id"] for row in train_rows}
unseen_dev = sum(row["label_id"] not in seen_train for row in filtered_dev)
coverage = len(filtered_dev) / len(dev_rows)
print(f"Train: {len(train_rows)} QA / {len(train_ids)} images")
print(f"Dev: {len(filtered_dev)} in-vocab / {len(dev_rows)} total QA / {len(dev_ids)} images")
print(f"Selection: {len(selection_rows)} QA / 600 images; calibration: "
      f"{len(calibration_rows)} QA / 200 images")
print(f"Observed training answers: {len(seen_train)}/1000; unseen-class dev QA: {unseen_dev}")
print("Development structural types:", dict(Counter(r["question_type"] for r in dev_rows)))

# %% [markdown]
# ## 2. 冻结 CLIP 并提取图像、问题特征
#
# CLIP ViT-B/32 的两个编码器都不更新。图像与文本各输出 512 维归一化向量；
# 融合特征为 `[q,v,q*v,|q-v|]`，仅文本特征为 `[q,0,0,0]`。

# %%
weight_path = RAW / "ViT-B-32.pt"
expected_sha = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
assert hashlib.sha256(weight_path.read_bytes()).hexdigest() == expected_sha
clip_model, preprocess = clip.load(str(weight_path), device=DEVICE, jit=False)
clip_model = clip_model.float().eval()
for parameter in clip_model.parameters():
    parameter.requires_grad_(False)

class ImageDataset(Dataset):
    def __init__(self, names):
        self.names = names
    def __len__(self):
        return len(self.names)
    def __getitem__(self, index):
        name = self.names[index]
        with Image.open(DATA / "images" / name) as image:
            return name, preprocess(image.convert("RGB"))

cache_hash = hashlib.sha256(train_path.read_bytes() + dev_path.read_bytes()
                            + expected_sha.encode()).hexdigest()[:12]
cache_path = RESULTS / f"gqa_features_{cache_hash}.pt"
if cache_path.is_file():
    features = torch.load(cache_path, map_location="cpu", weights_only=True)
else:
    image_names = sorted({row["image"] for row in train_rows + dev_rows})
    image_vectors = {}
    loader = DataLoader(ImageDataset(image_names), batch_size=64,
                        shuffle=False, num_workers=0)
    start = time.perf_counter()
    with torch.inference_mode():
        for names, pixels in loader:
            encoded = (F.normalize(clip_model.encode_image(pixels.to(DEVICE)).float(), dim=-1)
                       * FEATURE_SCALE).cpu()
            image_vectors.update(zip(names, encoded))
    print(f"Encoded {len(image_vectors)} GQA images in {time.perf_counter()-start:.1f}s")

    questions = train_rows + dev_rows
    question_vectors = {}
    start = time.perf_counter()
    with torch.inference_mode():
        for offset in range(0, len(questions), 128):
            batch = questions[offset:offset + 128]
            tokens = clip.tokenize([row["question"] for row in batch], truncate=True).to(DEVICE)
            encoded = (F.normalize(clip_model.encode_text(tokens).float(), dim=-1)
                       * FEATURE_SCALE).cpu()
            question_vectors.update((row["question_id"], vector)
                                    for row, vector in zip(batch, encoded))
    print(f"Encoded {len(question_vectors)} GQA questions in {time.perf_counter()-start:.1f}s")
    features = {"images": image_vectors, "questions": question_vectors}
    torch.save(features, cache_path)
print("Feature cache:", cache_path.name)

def vectors(rows, mode):
    values = []
    for row in rows:
        q = features["questions"][row["question_id"]]
        if mode == "fusion":
            v = features["images"][row["image"]]
            values.append(torch.cat((q, v, q * v, (q - v).abs())))
        else:
            zeros = torch.zeros_like(q)
            values.append(torch.cat((q, zeros, zeros, zeros)))
    return torch.stack(values)

# %% [markdown]
# ## 3. 相同设置训练分类头
#
# 两组都用 2048→512→1000 的 ReLU、dropout 0.2 分类头；AdamW 学习率 8e-4、
# 权重衰减 0.01、batch 256、16 轮。只在 600 张选模图片上选最佳轮次。

# %%
class AnswerHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2048, 512), nn.ReLU(),
                                 nn.Dropout(0.2), nn.Linear(512, len(vocabulary)))
    def forward(self, x):
        return self.net(x)

def logits_for(head, x):
    head.eval()
    with torch.inference_mode():
        return torch.cat([head(batch.to(DEVICE)).cpu() for batch in x.split(512)])

def train_model(mode):
    torch.manual_seed(SEED + 11)
    head = AnswerHead().to(DEVICE)
    optimizer = torch.optim.AdamW(head.parameters(), lr=8e-4, weight_decay=0.01)
    x_train = vectors(train_rows, mode)
    y_train = torch.tensor([row["label_id"] for row in train_rows], dtype=torch.long)
    x_select = vectors(selection_rows, mode)
    y_select = torch.tensor([row["label_id"] for row in selection_rows], dtype=torch.long)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=BATCH_SIZE,
                        shuffle=True, generator=torch.Generator().manual_seed(SEED))
    best_accuracy, best_epoch, best_state = -1.0, 0, None
    history = []
    for epoch in range(1, EPOCHS + 1):
        head.train()
        total_loss = 0.0
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
        select_logits = logits_for(head, x_select)
        accuracy = (select_logits.argmax(1) == y_select).float().mean().item()
        history.append({"epoch": epoch, "train_loss": total_loss / len(y_train),
                        "selection_accuracy": accuracy})
        if accuracy > best_accuracy:
            best_accuracy, best_epoch = accuracy, epoch
            best_state = copy.deepcopy(head.state_dict())
        print(f"{mode:6s} epoch={epoch} loss={history[-1]['train_loss']:.4f} "
              f"selection_acc={accuracy:.3f}", flush=True)
    head.load_state_dict(best_state)
    return head, history, best_epoch, best_accuracy

text_head, text_history, text_epoch, text_selection = train_model("text")
fusion_head, fusion_history, fusion_epoch, fusion_selection = train_model("fusion")
selected = "fusion" if fusion_selection >= text_selection else "text"
heads = {"text": text_head, "fusion": fusion_head}
print("Selected:", selected)

# %% [markdown]
# ## 4. 开发集 Exact Match 与置信度
#
# 200 张校准图片只拟合 softmax 温度。报告词表内和未过滤两种口径；
# GQA 没有 VQA v2 的 10 位人工答案，因此不可把这里的指标称为 VQA Accuracy。

# %%
def fit_temperature(logits, labels):
    logits, labels = logits.to(DEVICE), labels.to(DEVICE)
    log_temp = nn.Parameter(torch.zeros((), device=DEVICE))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=45)
    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / log_temp.exp(), labels)
        loss.backward()
        return loss
    optimizer.step(closure)
    return float(log_temp.detach().exp().clamp(0.05, 20.0))

def score(logits, rows):
    predicted = logits.argmax(1).tolist()
    return {"exact_match": sum(index == row["label_id"]
                               for index, row in zip(predicted, rows)) / len(rows),
            "questions": len(rows)}

all_logits, temperatures, scores = {}, {}, {}
for mode, head in heads.items():
    selection_logits = logits_for(head, vectors(selection_rows, mode))
    calibration_logits = logits_for(head, vectors(calibration_rows, mode))
    dev_logits = logits_for(head, vectors(dev_rows, mode))
    all_logits[mode] = dev_logits
    temperatures[mode] = fit_temperature(
        calibration_logits,
        torch.tensor([row["label_id"] for row in calibration_rows]),
    )
    indices = [i for i, row in enumerate(dev_rows) if row["label_id"] >= 0]
    scores[mode] = {
        "selection": score(selection_logits, selection_rows),
        "calibration": score(calibration_logits, calibration_rows),
        "filtered_dev": score(dev_logits[indices], filtered_dev),
        "unfiltered_dev": score(dev_logits, dev_rows),
    }
    print(mode, scores[mode], "temperature", round(temperatures[mode], 3))

majority_answer = Counter(row["answer"] for row in train_rows).most_common(1)[0][0]
majority_accuracy = sum(row["answer"] == majority_answer for row in dev_rows) / len(dev_rows)
types = sorted({row["question_type"] for row in dev_rows})
by_type = {}
for question_type in types:
    indices = [i for i, row in enumerate(dev_rows) if row["question_type"] == question_type]
    by_type[question_type] = {
        mode: score(logits[indices], [dev_rows[i] for i in indices])
        for mode, logits in all_logits.items()
    }
print("By structural question type:", by_type)

# %% [markdown]
# ## 5. 保存曲线、预测、模型与 HTML 所需数据
#
# HTML 使用真实开发题。置信度来自独立 200 张图片的温度校准，不能保证对任意新问题可靠。
# 后续跨 VQA v2/GQA 比较只比较同一数据集内的相对增益，不把不同数据集的绝对分数
# 当作同一测试难度。

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for mode, history in (("text", text_history), ("fusion", fusion_history)):
    axes[0].plot([row["epoch"] for row in history],
                 [row["train_loss"] for row in history], marker="o", label=mode)
    axes[1].plot([row["epoch"] for row in history],
                 [row["selection_accuracy"] for row in history], marker="o", label=mode)
for axis in axes:
    axis.grid(alpha=0.2)
    axis.legend()
axes[0].set(xlabel="Epoch", ylabel="Cross-entropy", title="Training loss")
axes[1].set(xlabel="Epoch", ylabel="Exact Match", title="Model-selection accuracy")
fig.tight_layout()
fig.savefig(RESULTS / "gqa_training_curves.png", dpi=150)
plt.close(fig)

fig, axis = plt.subplots(figsize=(7, 3.8))
positions = list(range(len(types)))
axis.bar([x - 0.18 for x in positions],
         [by_type[t]["text"]["exact_match"] for t in types], 0.36, label="text")
axis.bar([x + 0.18 for x in positions],
         [by_type[t]["fusion"]["exact_match"] for t in types], 0.36, label="fusion")
axis.set_xticks(positions, types)
axis.set_ylim(0, 1)
axis.set_ylabel("Unfiltered development Exact Match")
axis.legend()
fig.tight_layout()
fig.savefig(RESULTS / "gqa_by_type.png", dpi=150)
plt.close(fig)

summary = {
    "task": "GQA v1.2 balanced Top-1000 short-answer classification, development only",
    "source": train_manifest["official_questions_url"],
    "seed": SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
    "train_manifest_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
    "dev_manifest_sha256": hashlib.sha256(dev_path.read_bytes()).hexdigest(),
    "train_images": len(train_ids), "train_questions": len(train_rows),
    "dev_images": len(dev_ids), "dev_filtered_questions": len(filtered_dev),
    "dev_all_questions": len(dev_rows), "dev_vocab_coverage": coverage,
    "train_observed_answers": len(seen_train), "dev_unseen_class_questions": unseen_dev,
    "selection_images": len(selection_ids), "calibration_images": len(calibration_ids),
    "selected_model": selected, "best_epoch": {"text": text_epoch, "fusion": fusion_epoch},
    "scores": scores, "by_question_type": by_type,
    "majority_answer": majority_answer, "majority_unfiltered_accuracy": majority_accuracy,
    "temperatures": temperatures,
    "head_trainable_params": sum(parameter.numel() for parameter in heads[selected].parameters()),
    "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU",
    "python": platform.python_version(), "torch": torch.__version__,
    "metric_note": "Exact Match against one GQA short answer per question; not VQA v2 Accuracy.",
}
(RESULTS / "gqa_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
torch.save({"state_dict": heads[selected].state_dict(), "vocabulary": vocabulary,
            "selected_model": selected, "temperature": temperatures[selected]},
           RESULTS / "gqa_head.pt")

probabilities = {mode: (logits / temperatures[mode]).softmax(1)
                 for mode, logits in all_logits.items()}
prediction_rows = []
for index, row in enumerate(dev_rows):
    record = {key: row[key] for key in ("question_id", "image_id", "image",
                                         "question", "answer", "question_type", "label_id")}
    record["image_url"] = dev_manifest["image_urls"][row["image_id"]]
    record["models"] = {}
    for mode in ("text", "fusion"):
        probability, predicted_id = probabilities[mode][index].max(0)
        record["models"][mode] = {
            "answer": vocabulary[int(predicted_id)],
            "confidence": round(float(probability), 4),
            "exact_match": int(predicted_id) == row["label_id"],
        }
    prediction_rows.append(record)
(RESULTS / "gqa_predictions.json").write_text(
    json.dumps(prediction_rows, ensure_ascii=False, indent=2),
    encoding="utf-8", newline="\n")
print(f"Saved GQA summary, {len(prediction_rows)} predictions, plots and local head")
