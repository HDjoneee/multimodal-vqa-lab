# HTML 前端

| 页面 | 用途 | 数据来源 |
| --- | --- | --- |
| [patch_attention.html](patch_attention.html) | v6 的四组对照、三种子成绩、同图不同问题热图 | `results/patch_attention/` |
| [dataset_comparison.html](dataset_comparison.html) | VQA v2 与 GQA 的图像贡献对比 | `results/` |
| [three_way.html](three_way.html) | 仅文本、冻结图文、视觉末层微调 | `results/` |
| [scale4000.html](scale4000.html) | v4 训练图扩充结果 | `results/` |

这里存放模板、导出器与可直接打开的 HTML。图像从 COCO 或 Visual Genome 的公开地址加载，浏览图片需要联网；表格、分数、热图权重嵌入在 HTML 中。前端只展示已生成的结果，不参与模型训练或评分。
