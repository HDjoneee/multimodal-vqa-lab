# 课程作业待办完成情况

2026-12-08：原有五项待办均已完成。详细实验结果见 [GQA 对比报告](gqa_comparison.md) 与 [IEEE 论文 PDF](../output/pdf/main.pdf)。

## v6 对照实验完成状态

- [x] 四组 × 三种子从头训练；冻结 CLIP 和固定分类头训练预算。
- [x] 新冻结 700 图评价集；保存所有 6,598 题的逐题预测和完整指标。
- [x] 图片配对 bootstrap、按题型分析、独立结果复核。
- [x] 已执行 ipynb、HTML 前端、7 页论文 PDF 和源码分别归档。
- [ ] 正式提交前将论文首页的作者、单位和邮箱占位信息换成实际资料。

## 1. Params 总表

- [x] 统计 CLIP 图像编码器、文本编码器和分类头参数：87,849,216 + 63,428,097 + 1,562,088 = 152,839,401。
- [x] 列出三组可训练参数及占比：纯文本／冻结图文各 1,562,088（1.02%）；末层微调 9,044,712（5.92%）。
- [x] 写入论文 Table IV，原始机器输出在 `results/cost_table.json`。

## 2. MACs / FLOPs

- [x] 在 `scripts/benchmark_cost.py` 按 CLIP ViT-B/32 的卷积、线性层和注意力矩阵乘法解析计算。
- [x] 论文注明 224×224 图像、77 token、batch 1；不计 LayerNorm、激活、其他逐元素运算、预处理和磁盘 IO；FLOPs 约为 2×MACs。
- [x] 写入 Table IV：纯文本 2.981 G MACs；两组图文模型 7.390 G MACs。

## 3. 推理延时 / 显存

- [x] RTX 4060 上每组预热 5 次、随机顺序重复 30 次，报告同步前向推理中位数：16.74 / 33.46 / 28.72 ms。
- [x] 使用 `torch.cuda.max_memory_allocated()` 记录峰值：601.5 / 608.9 / 608.9 MiB。
- [x] 三组数据进入 Table IV 和 `results/cost_table.json`。该测量不包含图像解码、缩放、分词、IO 和主机到 GPU 传输；冻结融合与末层微调推理图相同，实测延时差应视为运行波动。

## 4. HTML 演示与录屏

- [x] 录制 `demo/three_way.html` 的 **37.48 秒**演示：`demo/three_way_walkthrough.webm`，同一问题展示三组答案和置信度，并切换筛选项。
- [x] 把 4 张真实开发集问题的浏览器截图放入论文 Figure 3 和 Figure 4：`paper/figures/three_way_case_{00,07,18,19}.png`。
- [x] 新增 `demo/dataset_comparison.html`，并在浏览器中确认 VQA 与 GQA 两组示例图片和结果都能显示。

## 5. 英文 IEEE 论文

- [x] 使用 IEEEtran conference LaTeX 模板；当前 PDF 为 **7 页**，满足课程要求的 6–9 页。
- [x] 包含 Introduction、Related Work、Datasets and Evaluation Protocol、Model and Training、Experimental Results、Computational Cost、Discussion and Limitations、Conclusion。
- [x] 使用 `docs/related_work.md` 的参考文献，并补入 GQA 与 Visual Genome 的 BibTeX。
- [x] 编译、逐页渲染并检查 PDF：`paper/main.tex` → `output/pdf/main.pdf`。

论文首页仍使用 **Course Project Team** 占位；正式提交前需填写实际作者、学校／单位和邮箱。内部 VQA v2 与 GQA 各 800 张保留测试图已在固定模型后各评估一次，未用于调参；详见 [最终评价 Notebook](../notebooks/v5-2datasets-final-evaluation.ipynb)。下一版只用开发集迭代，见 [改进计划](gqa_comparison.md#下一次改进)。
