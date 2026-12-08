# %% [markdown]
# # VQA v2 与 GQA：固定模型后的保留集最终评价
#
# 本 Notebook 汇总已完成的**一次性**内部保留集评估；原始评估代码见 `scripts/final_test.py`。
# 该脚本在读取测试标签前先验证开发集旧预测，随后用固定的 CLIP、分类头和校准温度推理。
# VQA v2 与 GQA 各有 800 张保留图片；模型未在这些图片上训练或调参。
# 因为早期 Notebook 仅保存图文头，`scripts/recover_text_heads.py` 按原种子重现纯文本头，
# 并逐题核对了全部词表内开发集预测，确保与旧实验相同。

# %%
from __future__ import annotations

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.cwd()
if not (ROOT / "scripts" / "final_test.py").is_file():
    ROOT = next((p for p in (ROOT, *ROOT.parents)
                 if (p / "scripts" / "final_test.py").is_file()), None)
if ROOT is None:
    raise FileNotFoundError("Run from the repository root")
RESULTS = ROOT / "results"

def read(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))

def pct(value):
    return str(Decimal(str(100 * value)).quantize(Decimal("0.01"),
                                                  rounding=ROUND_HALF_UP)) + "%"

dev = {"vqa": read("scale4000_summary.json"), "gqa": read("gqa_summary.json")}
test = {name: read(f"{name}_final_test_summary.json") for name in ("vqa", "gqa")}
significance = {name: read(f"{name}_final_significance.json")
                for name in ("vqa", "gqa")}
for name in ("vqa", "gqa"):
    assert dev[name]["dev_images"] == test[name]["test_images"] == 800
    assert test[name]["train_manifest_sha256"] == dev[name]["train_manifest_sha256"]
    assert test[name]["development_manifest_sha256"] == dev[name]["dev_manifest_sha256"]
    assert test[name]["selected_model"] == "fusion"
    assert test[name]["archived_dev_preflight_matches_per_group"] == 24
    assert significance[name]["images"] == 800
    assert significance[name]["filtered_questions"] == test[name]["test_filtered_questions"]
    for mode in ("text", "fusion"):
        assert abs(significance[name]["accuracy"][mode]
                   - test[name]["scores"][mode]["filtered_test"]["exact_match"]) < 1e-12
print("清单哈希、800 张图片、测试问题数、模型选择和显著性输入均已核对。")

# %% [markdown]
# ## 1. 开发集与保留集成绩
#
# 两个数据集各自有独立 Top-1,000 答案词表。这里比较**同一数据集内**纯文本与图文的差值。
# “词表内”过滤了参考答案不在词表中的问题；“全部题目”把这类问题计为错误。
# GQA 每题一个短答案，因此这里是分类 Exact Match，而非 VQA v2 官方 VQA Accuracy。

# %%
for name, label in (("vqa", "VQA v2"), ("gqa", "GQA balanced")):
    print(f"\n{label}：训练 {dev[name]['train_images']:,} 张图 / {dev[name]['train_questions']:,} 题；"
          f"保留集 {test[name]['test_images']} 张图 / "
          f"{test[name]['test_filtered_questions']:,} 词表内题 / "
          f"{test[name]['test_questions']:,} 全部题")
    for mode, title in (("text", "纯文本"), ("fusion", "图文融合")):
        dev_filtered = dev[name]["scores"][mode]["filtered_dev"]["exact_match"]
        test_filtered = test[name]["scores"][mode]["filtered_test"]["exact_match"]
        test_all = test[name]["scores"][mode]["unfiltered_test"]["exact_match"]
        print(f"  {title:5s} 开发词表内 {pct(dev_filtered)}；"
              f"保留词表内 {pct(test_filtered)}；保留全部题 {pct(test_all)}")

# %% [markdown]
# ## 2. 同图配对检验
#
# `scripts/significance_test.py` 对同一图片的问题做成对比较。McNemar 检验看两组谁独自答对
# 的次数更多；图片级 bootstrap 把同一图片上的多道问题一起抽样，重复 10,000 次。
# 置信区间只针对固定模型和这组图片，不代表不同随机种子间的训练方差。

# %%
for name, label in (("vqa", "VQA v2"), ("gqa", "GQA balanced")):
    pair = significance[name]["pairs"]["fusion_vs_text"]
    gain = 100 * pair["difference"]
    low = 100 * pair["bootstrap"]["ci95_low"]
    high = 100 * pair["bootstrap"]["ci95_high"]
    p = pair["mcnemar"]["p_value"]
    print(f"{label}: 图文－纯文本 {gain:+.2f} 点；"
          f"图片级 95% CI [{low:+.2f}, {high:+.2f}] 点；McNemar p={p:.2e}")
    assert low > 0 and p < 0.05

# %% [markdown]
# ## 3. 可视化与后续使用边界
#
# 这两套保留集的结果已经报告。后续模型改动应只在开发集上尝试；不能根据这里的结果
# 反复选择新模型，否则保留集会逐渐变成开发集。若要比较新的最终版本，应另找独立测试集
# 或走各数据集的官方测试协议。

# %%
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
for axis, (name, label) in zip(axes, (("vqa", "VQA v2"), ("gqa", "GQA"))):
    for index, mode in enumerate(("text", "fusion")):
        d = 100 * dev[name]["scores"][mode]["filtered_dev"]["exact_match"]
        t = 100 * test[name]["scores"][mode]["filtered_test"]["exact_match"]
        axis.bar(index - 0.18, d, width=0.35, color="#9bb6d5",
                 label="Development" if index == 0 else None)
        axis.bar(index + 0.18, t, width=0.35, color="#24618e",
                 label="Held-out" if index == 0 else None)
        axis.text(index + 0.18, t + 0.7, f"{t:.1f}", ha="center", fontsize=8)
    axis.set_xticks([0, 1], ["Text", "Image + text"])
    axis.set_title(label)
    axis.set_ylim(0, 55)
    axis.grid(axis="y", alpha=0.15)
axes[0].set_ylabel("In-vocabulary Exact Match (%)")
axes[1].legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig(RESULTS / "final_test_comparison.png", dpi=180)
plt.close(fig)
print("Saved results/final_test_comparison.png")
