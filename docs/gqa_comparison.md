# GQA 小规模子集对比实验（v5）

## 数据来源与划分

- 问题和短答案来自 [GQA 官方 v1.2](https://cs.stanford.edu/people/dorarad/gqa/download.html) 的 `train_balanced_questions.json` 和 `val_balanced_questions.json`；图片来自 [Visual Genome 原图元数据](https://homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/image_data.json.zip) 指向的原图。没有使用场景图、GQA 官方 test 标注或生成式 VLM。
- 下载脚本用 HTTP Range 只提取官方问题 ZIP 中的两个 balanced 成员，不下载整个图片 ZIP。原始下载记录保存在本地 `data/gqa/source_record.json`（原始数据被 Git 忽略）。训练问题 SHA256：`c600b8301c67ee3eac1b4b9af8a35f776589f045f245fd5b15c50c97fa244d6b`；验证问题 SHA256：`2f675643c0cfffe0485dbae0c0c0dfc16b547443309a98544502bc1ae87c0779`。
- 只用官方 balanced **训练集的全部 943,000 道问题**，按短答案频率建立独立的 Top-1,000 词表。选入小训练子集的图片必须有至少 6 道词表内问题；按每张图片的问题密度分层抽样，随机种子 42。为使两套数据训练规模接近，每张 GQA 图片最多保留 12 道词表内问题。
- GQA 训练：4,000 张图片、42,106 道问题，实际出现 910/1,000 个答案类别。VQA v2 v4 训练：4,000 张图片、42,065 道问题，实际出现 985/1,000 类。两边训练问答数只差 41 道；两套词表分别建立，答案分布和标注规则不同。
- 官方 GQA balanced 验证图片按图片 ID 随机分成两个互不重叠的候选池，再各抽 800 张做内部开发集和保留测试集。开发集共 13,007 道问题，其中 12,800 道答案在词表内（98.41%）。开发图片再分为 600 张选训练轮次、200 张拟合 softmax 温度。模型选择、训练轮次与温度固定后，**保留测试集 800 张图片只评估一次，且未用于调参。**

## 模型与评价

两组都用开源 CLIP ViT-B/32 的冻结图像编码器、文本编码器提取 512 维向量。图文组把 `[q, v, q*v, |q-v|]` 拼成 2,048 维；纯文本组用 `[q, 0, 0, 0]`，保持分类头的尺寸一致。分类头是 `Linear(2048,512) → ReLU → Dropout(0.2) → Linear(512,1000)`，可训练参数 1,562,088。两组都用 AdamW、学习率 `8e-4`、权重衰减 `0.01`、batch 256、最多 16 轮、种子 42，分别从相同随机种子初始化分类头。纯文本最优轮次为 13，图文为 11。

GQA 每题只有一个短答案，因此指标是**分类 Exact Match**，不是 VQA v2 官方十人标注的 VQA Accuracy。词表外答案的题目不进入训练；开发集报告词表内和全部题目的 Exact Match，后一种把词表外参考答案计为错误。即使参考答案在全局 Top-1,000 词表内，小训练子集也有 90 个类别未出现；开发集中这类答案对应 90 道题。

| 数据集 / 输入 | 词表内开发集 Exact Match | 全部开发集 Exact Match | 图文相对纯文本提升 |
| --- | ---: | ---: | ---: |
| VQA v2 v4，纯文本 | 37.81% | 34.07% | — |
| VQA v2 v4，图文 | 45.70% | 41.19% | +7.89 个百分点 |
| GQA balanced，纯文本 | 35.04% | 34.48% | — |
| GQA balanced，图文 | 42.13% | 41.45% | +7.09 个百分点 |

同一数据集内，两组模型在相同开发问题上比较。按**图片整体重采样**的 10,000 次配对 bootstrap（种子 42）得到词表内图文增益的 95% 区间：VQA v2 **[+6.66, +9.15]** 个百分点，GQA **[+5.86, +8.33]** 个百分点。这里的区间描述固定模型在开发图片样本上的不确定性；它不是不同训练随机种子的方差，也不是正式测试集成绩。由于两套词表、题目分布、标注规则和词表覆盖率不同，**不能拿 45.70% 与 42.13% 的绝对值判断哪个数据集更难**。

GQA 结构类型的**全部开发题目** Exact Match：

| 类型 | 题数 | 纯文本 | 图文 |
| --- | ---: | ---: | ---: |
| query | 6,770 | 18.83% | 29.72% |
| verify | 2,686 | 51.68% | 57.67% |
| logical | 1,476 | 57.66% | 60.98% |
| choose | 1,662 | 45.07% | 42.72% |
| compare | 413 | 53.75% | 53.51% |

图像帮助最多的是开放查询 `query`；在 `choose`、`compare` 上这一次图文模型没有提高，后续应检查错误样本，并试用问题引导的区域或 patch 特征。不能仅凭这一次抽样和训练种子认定这些类型普遍会退化。GQA 高频答案基线（统一预测 `yes`）在全部开发题目上为 17.72%。

## 冻结模型后的一次性最终评价

旧版训练 Notebook 只存了所选图文头。为进行配对测试，`scripts/recover_text_heads.py` 按原种子和原特征缓存重现纯文本头；重现后，VQA v2 的 8,083 道及 GQA 的 12,800 道词表内开发题预测与旧版记录**逐题完全一致**。最终推理脚本还在读取测试清单前，对每套数据各抽 24 道开发题验证文本和图文两组在线 CLIP 推理与旧预测一致。然后才读取保留集标签，固定模型和温度，各评一次。

| 保留集（各 800 图） | 词表内题 / 全部题 | 纯文本词表内 | 图文词表内 | 纯文本全部题 | 图文全部题 |
| --- | ---: | ---: | ---: | ---: | ---: |
| VQA v2 内部测试 | 8,072 / 8,919 | 38.42% | **44.87%** | 34.77% | **40.61%** |
| GQA balanced 内部测试 | 12,830 / 13,010 | 35.48% | **41.39%** | 34.99% | **40.81%** |

使用仓库已有的 `scripts/significance_test.py` 做同题配对检验：VQA v2 图文比纯文本高 **6.45** 个百分点，按图片重采样的 95% 区间 **[+5.19,+7.73]**，McNemar `p=7.51e-29`；GQA 高 **5.91** 点，区间 **[+4.73,+7.10]**，`p=3.73e-29`。两套独立保留集都支持同一数据集内的图像输入增益。这里仍是官方验证集划出的**内部测试子集**，不是 VQA v2 或 GQA 官方榜单测试集。上述结果公布后，这批内部测试图片不再用于选择下一版超参数或模型。

## 可复现流程

在仓库根目录运行。默认把原始 GQA 文件放在被 Git 忽略的 `data/gqa/`。若要放到其他磁盘，先设置环境变量 `VQA_GQA_ROOT`。CLIP 权重和依赖的准备见仓库根目录 README。

```powershell
python -m pip install -r requirements.txt
python scripts/download_gqa_sources.py
python scripts/prepare_gqa.py --stage manifests --max-train-qa-per-image 12
python scripts/prepare_gqa.py --stage images --workers 12
python scripts/build_notebook.py --source scripts/gqa_experiment_source.py --output notebooks/v5-42106-2-gqa.ipynb --execute
python scripts/compare_datasets.py
python scripts/export_dataset_comparison.py
python scripts/benchmark_cost.py
python scripts/significance_test.py
python scripts/build_paper_assets.py
```

本次冻结模型后的最终评价另执行了以下命令，执行顺序为先重现并核对开发集预测、再运行测试推理、最后做配对检验。VQA v2 的原始图片和 GQA 原始图片保存在本地忽略目录；命令中的环境变量须按本机位置设置。

```powershell
python scripts/prepare_data.py --sampling top1000-test --download-images
python scripts/prepare_gqa.py --stage images --include-test-images
python scripts/recover_text_heads.py vqa
python scripts/recover_text_heads.py gqa
python scripts/final_test.py vqa
python scripts/final_test.py gqa
python scripts/significance_test.py --predictions results/vqa_final_test_predictions.json --output results/vqa_final_significance.json --groups text,fusion --pairs fusion:text
python scripts/significance_test.py --predictions results/gqa_final_test_predictions.json --output results/gqa_final_significance.json --groups text,fusion --pairs fusion:text
python scripts/build_notebook.py --source scripts/final_evaluation_source.py --output notebooks/v5-2datasets-final-evaluation.ipynb --execute
```

主要产物：[GQA 训练 Notebook](../notebooks/v5-42106-2-gqa.ipynb)、[最终评价 Notebook](../notebooks/v5-2datasets-final-evaluation.ipynb)、[GQA 开发指标](../results/gqa_summary.json)、[VQA 最终测试](../results/vqa_final_test_summary.json)、[GQA 最终测试](../results/gqa_final_test_summary.json)、[两数据集配对对比](../results/dataset_comparison.json)、[HTML 展示](../demo/dataset_comparison.html)、[计算成本](../results/cost_table.json)、[IEEE 论文源码](../paper/main.tex)与 [PDF](../output/pdf/main.pdf)。`results/gqa_head.pt`、纯文本头权重、特征缓存、原始图片和问题文件较大，已被 Git 忽略；论文和 HTML 中的数值与示例来自真实运行结果。

## 下一次改进

1. 后续改模型只用现有开发集迭代；这批内部测试结果已经公布，不能反复用来挑选下一版。若需新的最终结论，应另留独立样本或使用官方测试协议。
2. 在开发集上扩大训练图片数，优先补训练子集中缺失的答案类别，并同时报告词表内和全部问题准确率。
3. 针对 GQA `query` 和 `compare`、VQA v2 `number` 的典型错误，尝试问题引导的图像 patch/区域特征，而非只用全局 CLIP 图像向量；保留纯文本对照组。
