# 文档导航

| 文档 | 内容 |
| --- | --- |
| [图像块注意力实验](experiments/patch_attention.md) | v6 的控制变量、评价协议、结果与限制 |
| [GQA 与 VQA v2 对比](gqa_comparison.md) | v5 的两个公开数据集及内部保留集评价 |
| [v4 训练规模实验](accuracy_v4.md) | VQA v2 扩充至 4,000 张训练图 |
| [相关工作](related_work.md) | 参考文献与引用状态 |
| [工作记录](log.md) | 各次提交与实验变动 |
| [课程要求检查](TODO.md) | 已完成项目的提交检查项 |

提交文件按用途分开：实验代码与冻结划分在 `experiments/`，执行记录在 `notebooks/`，论文 LaTeX/PDF 在 `paper/`、`output/pdf/`，HTML 模板与导出器在 `demo/`，可审计的数值和预测在 `results/`。历史通用脚本保留在 `scripts/`，避免破坏旧 Notebook 的复现路径。
