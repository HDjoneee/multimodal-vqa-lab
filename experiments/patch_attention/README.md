# VQA v2 图像块注意力对照实验

本目录只放 **实验源代码与冻结的评价图片清单**。运行记录在 `notebooks/`，指标与逐题预测在 `results/patch_attention/`，论文在 `paper/`，前端在 `demo/`。原有 v1–v5 代码和结果保留，以便复核历史结论。

## 实验问题

冻结 CLIP ViT-B/32 后，当前问题引导的 49 块加权是否比均匀图像块更有用？为排除模型只依靠更多参数的解释，还要比较一个参数数目相同、但注意力收到无关问题的负对照。

| 组 | 图像特征 | 用于图像块打分的问题 | 可训练参数 |
| --- | --- | --- | ---: |
| `global` | 仅整图 CLS 向量 | 不使用 | 1,562,088 |
| `uniform` | 80% 整图 + 20% 均匀块平均 | 不使用 | 1,562,088 |
| `attention` | 80% 整图 + 20% 块加权和 | 真实问题 | 1,693,160 |
| `shuffled` | 80% 整图 + 20% 块加权和 | 固定的无关训练问题 | 1,693,160 |

四组都用相同的 2048→512→1000 分类头，从相同的每种子随机初始权重训练；CLIP 图像和文本编码器均冻结。注意力用两个无偏置的 512→128 投影、缩放点积和 49 块 softmax。`attention` 与 `shuffled` 网络结构和参数量相同，只有注意力所见问题是否对应当前图片与问题不同。无关问题的映射在训练前固定，且训练图片上的供体问题来自另一张图片；分类头一直看到真实问题。

## 数据与预先固定的规则

- 训练：原 VQA v4 的 4,000 张 COCO train2014 图片、42,065 道词表内题目；词表为仅从官方训练标注构建的 Top-1,000 短答案。
- 轮次选择：原开发集 600 张图片、6,128 道词表内题；另外 200 张开发图片、1,955 道词表内题只用于拟合展示置信度的温度。温度不会改变预测类别。
- 新评价集：`fresh_holdout_images.json` 在训练前冻结 700 张 COCO val2014 图片。排除 v4 训练、开发、旧内部测试及早期 pilot 开发/测试图片；候选图至少有 6 道词表内多数答案题且本机已有原图。固定种子 `20261209` 从 718 张候选图抽取 700 张。此选择机制使其绝对分数不能被当成官方 VQA 榜单成绩。
- 训练：种子 `42/43/44`，16 epoch，batch 256，AdamW 学习率 `8e-4`、权重衰减 `0.01`，交叉熵；四组每种子使用相同的 batch 顺序、分类头初始化和预算，按 600 图开发集的 Exact Match 选轮次。
- 预先固定图像块比例为 20%，依据项目外的先前探索确定；不依据新 700 图的结果调整。报告所有种子，不选最优种子。
- 主指标：700 图全部题目的 10 人答案 VQA-style；次指标：多数答案在词表内的题目上的 Exact Match。词表外多数答案的题目仍参加全部题目 VQA-style；模型只能输出 1,000 类。以图片为单位对三个固定种子平均后的逐题差值配对 bootstrap 10,000 次，另列三个种子的单独成绩。区间不包含训练种子选择和数据来源偏差的不确定性。

## 复现

准备官方 VQA v2 标注、COCO 图片、OpenAI CLIP ViT-B/32 权重和 v4 冻结数据清单。源代码默认读取仓库内的 `data/` 与 `vendor/`，也支持项目已有的 `VQA_DATA_ROOT`、`VQA_RAW_ROOT`、`VQA_IMAGE_ROOT`、`VQA_VENDOR_ROOT` 环境变量。生成冻结图片清单时还需早期 pilot 和旧内部测试清单，可用 `VQA_PILOT_MANIFEST`、`VQA_OLD_TEST_MANIFEST` 指定；仓库已经提交了本次固定图片 ID，通常无需重新抽样。

```powershell
python experiments/patch_attention/prepare_holdout.py
python scripts/build_notebook.py --source experiments/patch_attention/experiment_source.py --output notebooks/v6-42065-4-patch-attention.ipynb --execute
python demo/export_patch_attention.py
python experiments/patch_attention/verify_results.py
```

复核脚本不加载模型权重，而是从官方验证标注和保存的逐题预测 ID 重算全部指标、按题型结果与 10,000 次图片配对 bootstrap 区间，同时检查训练、开发、旧测试和新评价图片之间没有重叠。复跑时需要与准备留出集时相同的 `VQA_DATA_ROOT`、`VQA_RAW_ROOT`、`VQA_OLD_TEST_MANIFEST`、`VQA_PILOT_MANIFEST` 环境变量。

缓存特征和分类头保存在 `results/patch_attention/*.pt`，由 Git 忽略。Notebook、指标、预测 ID、图表与 HTML 是提交产物。
