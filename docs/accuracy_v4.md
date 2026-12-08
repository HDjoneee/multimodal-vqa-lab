# v4：增加训练图片后的准确率实验

日期：2026-12-08。目标是只改变训练数据规模，观察分类准确率是否提高。v3 的 2,000 张训练图片全部保留，再从官方 VQA v2 train 中按每图词表内问题数的密度分层补入 2,000 张。开发集仍是原来的 800 张官方 val 图片；留出的另 800 张测试图片没有参与本轮实验。

## 固定条件与数据

| 项目 | v3 | v4 |
| --- | ---: | ---: |
| 训练图片 | 2,000 | 4,000 |
| 训练问答对 | 20,989 | 42,065 |
| 训练中实际出现的答案类 | 900 / 1,000 | 985 / 1,000 |
| 开发集词表内题 | 8,083 | 同一批 8,083 题 |
| 开发集全部题 | 8,969 | 同一批 8,969 题 |
| 词表内开发题中，训练未见过其答案类的题 | 60 | 10 |

答案词表仍由**完整官方 train 标注**构造 Top-1,000；v4 没有根据开发集或测试集改词表。训练只用词表内答案；未过滤开发集中的 886 道词表外答案题仍照常评价，在 Exact Match 中无法答对。开发集的 8,083 个问题 ID、答案编号与 v3 已归档预测逐题一致。冻结 v3 清单的 SHA256 前 16 位分别为 `5836493a7ee85bd2`（train）和 `cb7c523f9ee3843a`（dev）；v4 训练清单为 `075ec89a2b4a4497`。清单写入时固定 LF 换行，以便 Windows 和其他平台得到相同哈希。

模型与 v3 相同：OpenAI CLIP ViT-B/32 的图像、文本编码器均冻结；512 维图像向量与 512 维问题向量组成 `[q, v, q*v, |q-v|]`，输入 `2048→512→1000` 的 ReLU、dropout 0.2 分类头。仅文本对照使用 `[q,0,0,0]`。两组都以 seed 42、AdamW（学习率 `8e-4`、权重衰减 `0.01`）、batch 256 训练 16 轮。开发集按图片划分的 600 张用于选最佳轮次，另 200 张仅拟合温度；同一模型最后在全部 800 张开发图片上报告结果。

## 实测结果

Exact Match 是预测短答案与 `multiple_choice_answer` 完全一致的比例。括号里的提升是 v4 减 v3 的**百分点**。

| 模型 | 词表内开发集：v3 → v4 | 未过滤开发集：v3 → v4 |
| --- | ---: | ---: |
| 仅文本 | 36.76% → 37.81%（+1.05） | 33.13% → 34.07%（+0.95） |
| 冻结 CLIP 图文融合 | **42.56% → 45.70%（+3.14）** | **38.35% → 41.19%（+2.83）** |

新图文模型在未过滤开发集的 VQA-style 分数为 49.48%；这是本项目基于 10 位人工答案实现的近似指标，不是官方 Test-Dev 成绩。图文模型最佳轮次是第 5 轮；之后训练损失继续下降而选模准确率没有同步上升，提示后续可检查过拟合。

固定图文模型，在相同题目上比较两个版本。以**图片**为单位进行 10,000 次配对 bootstrap，词表内准确率提升的 95% 区间为 **+2.20 至 +4.09 个百分点**；未过滤题为 **+1.99 至 +3.68 个百分点**。这是开发集的不确定性区间，不等于最终测试结论。详细数字见 `results/scale4000_comparison.json`。

| 未过滤开发题类型 | 题数 | v3 图文 | v4 图文 |
| --- | ---: | ---: | ---: |
| 是非 | 3,320 | 61.45% | 62.56% |
| 数量 | 1,257 | 27.13% | 32.46% |
| 其他 | 4,392 | 24.11% | 27.53% |

## 复现与展示

在仓库根目录且已安装 `requirements.txt`、备好官方标注、COCO 图片和 CLIP 权重后运行：

```powershell
python scripts/prepare_data.py --sampling top1000
python scripts/prepare_data.py --sampling top1000-dev --download-images
python scripts/expand_top1000_train.py --target-images 4000 --download-images
python scripts/build_notebook.py --source scripts/scale4000_experiment_source.py --output notebooks/v4-42065-2-scale.ipynb --execute
python scripts/compare_scale4000.py
python scripts/export_top1000_demo.py --summary results/scale4000_summary.json --predictions results/scale4000_predictions.json --output demo/scale4000.html
```

原始数据与图片可通过 `VQA_DATA_ROOT`、`VQA_RAW_ROOT`、`VQA_IMAGE_ROOT` 指向不同目录，CLIP 实现可通过 `VQA_VENDOR_ROOT` 指定。Notebook 留有每个代码单元的实际运行输出；HTML 展示 18 个真实开发集问答案例、答案与校准后的置信度，打开页面需要访问 COCO 图片服务器。分类头权重保存在本地 `results/scale4000_head.pt`，不提交 Git。

## 后续步骤

若将 v4 作为最终模型，应先锁定模型和评价代码，然后在留出的 800 张测试图片上**只评价一次**，再报告最终差异；测试成绩不参与之后的参数选择。若还有开发迭代，可继续在相同开发集上尝试增加官方 train 图片，并针对仍较弱的数量题和其他题研究问题引导的局部图像特征。每次只改一个主要因素，并保留词表、开发集和未过滤指标。
