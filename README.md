# AT3 累积式大作业

本仓库包含 AT3 的三部分交付：① 文献综述、② 技术复现、③ 离线 Agent 任务。

## ① 文献综述

- 文档：[01-文献综述.docx](01-文献综述.docx)
- 主题：YOLO 系列目标检测演进与小目标检测方法
- 核心文献 7 篇，其中 2024 年顶级会议论文 3 篇：
  - YOLOv9（ICLR 2024）
  - YOLOv10（NeurIPS 2024）
  - RT-DETR（CVPR 2024）
- 内容：知识图谱、核心文献对比表、SPD-Conv 专节、批判性分析，以及 ②/③ 的复现与 Agent 结果

## ② 技术复现：SPD-Conv

- 报告：[02-SPD-Conv技术复现.md](02-SPD-Conv技术复现.md) / [02-SPD-Conv技术复现.docx](02-SPD-Conv技术复现.docx)
- 结果图：[figures/](figures/)
- 最小代码：[spdconv/](spdconv/)

复现对象为 Sunkara & Luo 的 *No More Strided Convolutions or Pooling*（SPD-Conv, ECML PKDD 2022）。
载体为 YOLOv10n，仅将 P2–P4 下采样替换为 SPDConv，数据集为 Football Player Detection。

### 结果摘要

| 配置 | P | R | mAP@0.5 | football mAP@0.5 | 参数/M | GFLOPs |
| --- | --- | --- | --- | --- | --- | --- |
| YOLOv10n（基线） | 0.778 | 0.704 | 0.748 | 0.554 | 2.70 | 8.4 |
| + SPDConv | 0.898 | 0.682 | 0.775 | 0.604 | 3.69 | 10.7 |

### 结果图

![图1 基线与 +SPDConv 的 mAP@0.5](figures/spd_acc.png)

*图1　基线与 +SPDConv 的整体/足球类别 mAP@0.5*

![图2 参数与 GFLOPs](figures/spd_cost.png)

*图2　参数与 GFLOPs：SPD-Conv 以计算上升换取小目标精度*

![图3 精确率与召回率](figures/spd_pr.png)

*图3　P/R 变化：精确率提升，召回率小幅下降*

### 最小代码运行

```bash
pip install torch
python spdconv/spdconv.py
```

输出包含形状、无损重排、单像素保留与 SCDown 代价对比四项检查，CPU 即可运行。

## ③ 用 Agent 完成离线来源整理

- 目录：[03-agent/](03-agent/)
- 内容：离线来源包（5 篇摘要）、`task-contract.json`、`tool-schema.json`、确定性 agent tool loop、final-state validator
- 一键运行：

```bash
python 03-agent/harness/run_experiment.py
```

- 受控比较：`max_steps=3` 在第三次读取前预算耗尽，validator 失败；`max_steps=6` 读取 3 个来源并通过 validator
- 工件：`final-brief.md`、`trajectory.jsonl`、`tool-results.jsonl`、`evaluation.csv`、`error-note.md`、`provenance.json`、`analysis.md`

## 说明

- 原论文的图像分类实验未复现，只复现检测侧的核心机制；偏差已在报告第 6 节披露。
