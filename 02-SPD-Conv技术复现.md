# AT3-② 技术复现：SPD-Conv 无损下采样机制

> 基于 YOLOv10n 与足球小目标数据集的验证

**摘要：** 本报告复现 Sunkara 与 Luo 提出的 SPD-Conv 模块。该模块以空间到深度重排替代步幅卷积与池化，在降低分辨率时保留全部像素。复现以 YOLOv10n 为基线，仅在 P2–P4 三处下采样替换为 SPDConv，其余结构与训练协议保持不变，在 Football Player Detection 数据集上完成训练与测试。结果显示，整体 mAP@0.5 由 0.748 提升至 0.775，足球类别由 0.554 提升至 0.604；代价是参数量由 2.7 M 增至 3.69 M、GFLOPs 由 8.4 增至 10.7。增益方向与原论文一致，但数据集、基线不同，绝对数值不可直接对齐。

## 1. 复现对象与选择依据

① 的综述指出，小目标检测的信息损失首先发生在下采样环节：步幅卷积与池化在压缩分辨率时直接丢弃像素，浅层纹理与边缘难以在后续层恢复。SPD-Conv[1] 是该环节最直接、最可验证的改进，选择它复现有三点理由：

- **机制清晰**：空间到深度重排不含可学习参数；
- **可最小复现**：只需替换下采样算子，不改变检测头与训练框架；
- **与综述主线一致**：可直接检验"无损下采样是否带来小目标增益"。

复现载体为 YOLOv10n[2]：它以一致的双重标签分配实现 NMS-free 推理，结构较轻，适合在单卡预算内完成对照实验。复现只回答一个问题：在相同数据划分与训练轮数下，仅替换 P2–P4 下采样，SPD-Conv 能带来多少精度收益、付出多少计算代价。

## 2. 方法原理与实现

### 2.1 空间到深度重排

设输入特征为 `F ∈ R(H×W×C)`。SPD 层按坐标奇偶将其切分为四个子图：`F(2i,2j)`、`F(2i+1,2j)`、`F(2i,2j+1)` 与 `F(2i+1,2j+1)`，沿通道维拼接为 `4C×H/2×W/2`。四个切片互不重叠且覆盖全部像素，因此该变换是可逆的，不含可学习参数。随后接一个步幅为 1 的卷积完成通道映射与跨通道混合；由于重排已完成 2 倍降采样，卷积步幅必须为 1，否则会二次降采样。

### 2.2 代码实现

SPDConv 实现位于完整仓库 `ultralytics/nn/modules/conv.py`，核心代码如下：

```python
class SPDConv(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.spd = nn.Sequential(
            nn.Conv2d(4 * c1, c2, k, s, autopad(k, p, d),
                      groups=g, dilation=d, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU() if act is True
            else act if isinstance(act, nn.Module) else nn.Identity(),
        )

    def forward(self, x):
        x = torch.cat((x[..., ::2, ::2], x[..., 1::2, ::2],
                       x[..., ::2, 1::2], x[..., 1::2, 1::2]), 1)
        return self.spd(x)
```

四次切片覆盖全部像素，无信息丢弃；卷积步幅固定为 1。模块注册位于 `ultralytics/nn/modules/__init__.py` 与 `ultralytics/nn/tasks.py` 的 `base_modules`，模型配置为 `ultralytics/cfg/models/v10/yolov10n_SPDConv.yaml`，训练入口为 `main.py`。已验证模型可构建、可前向：输入 `torch.zeros(1,3,640,640)` 输出正常。

### 2.3 集成策略

复现仅在主干 P2、P3、P4 三处下采样使用 SPDConv，P5 与颈部仍保留 YOLOv10 的 SCDown。这样做的原因是：

- 浅中层特征图分辨率较高，细粒度信息对小目标最关键；
- 深层通道数大，若同样扩张 4 倍，参数与显存代价过高；
- 输出通道按 YOLO 的 width 缩放（n 尺度下为 32/64/128），与原论文"重排后卷积压缩通道"的策略一致。

### 2.4 最小复现代码

为便于在 GitHub 上直接运行，本报告提供一个不依赖 YOLOv10 仓库的最小实现：

- [`minimal_spdconv/spdconv.py`](minimal_spdconv/spdconv.py)
- [`minimal_spdconv/README.md`](minimal_spdconv/README.md)

运行方式：

```bash
pip install torch
python spdconv.py
```

脚本输出四项检查，结果如下（实际运行）：

```text
[1] shape: (1, 3, 64, 64) -> (1, 16, 32, 32)  (2x downsample)
[2] lossless: max|inverse(spd(x)) - x| = 0.0  (exact reconstruction)
[3] impulse at (1,1): stride-2 conv max=0.0 (lost); SPD max=1.0 (kept)
[4] 80x80, 64->128:
    SPD-Conv : 33.02 K params, 52.43 M MACs
    SCDown   : 8.77 K params, 14.03 M MACs
```

其中 [3] 直观说明机制：位于奇数坐标的单像素脉冲经过 stride-2 卷积后完全消失，而经 SPD 重排后被完整保留。[4] 说明在 64→128 通道、80×80 输入下，SPD-Conv 的参数量与 MACs 分别约为 SCDown 的 3.8 倍与 3.7 倍。

## 3. 复现过程与实验设置

复现流程如下：

```mermaid
flowchart LR
    A[环境与依赖] --> B[数据集与 data.yaml]
    B --> C[SPDConv 集成 P2–P4]
    C --> D[模型构建与前向校验]
    D --> E[60 轮训练]
    E --> F[测试集评估]
    F --> G[结果对照与偏差分析]
```

### 3.1 环境与数据准备

- **环境**：Python 3.10.5、PyTorch 2.5.1+cu121、CUDA 12.1、RTX 3060 Laptop（6 GB）。
- **数据来源**：Kaggle Football Player Detection，共 2 类（球员、足球）。
- **数据划分**：train 10,308 / val 972 / test 520 张；原始图像 1280×1280。
- **配置文件**：`data/football.yaml` 指向 `images/` 与 `labels/`，训练与测试统一 resize 到 640×640。
- **数据检查**：统计类别计数与空标签，确认足球实例在测试集仅 145 个，后续对 football 类别单独报告 mAP@0.5。

### 3.2 代码集成与构建校验

集成分四步完成：

1. 在 `ultralytics/nn/modules/conv.py` 中增加 `SPDConv` 类；
2. 在 `ultralytics/nn/modules/__init__.py` 导出，并在 `ultralytics/nn/tasks.py` 的 `base_modules` 中注册；
3. 复制 `yolov10n.yaml` 为 `yolov10n_SPDConv.yaml`，将 P2、P3、P4 三处下采样替换为 `SPDConv`，P5 与颈部保留 `SCDown`；
4. 构建并前向校验：输入 `torch.zeros(1,3,640,640)`，检查输出尺寸与 stride 是否符合预期。

构建结果显示：基线最小实现 2.776 M 参数，SPD 版 3.130 M 参数；实验记录的 +SPDConv 为 3.69 M，差异来自 SPD 后卷积的通道与核配置，具体见第 6 节第 2 条。

### 3.3 训练与评估

训练命令：

```bash
python main.py --model ultralytics/cfg/models/v10/yolov10n_SPDConv.yaml \
               --data data/football.yaml --epochs 60 --batch 8 --imgsz 640 --lr0 0.001 --amp
```

训练协议：60 轮、batch 8、初始学习率 0.001、混合精度、不启用早停；每轮在验证集上评估，保留验证集 mAP@0.5 最优的权重。训练完成后在 test 划分上评估，记录整体与 football 类别的 P、R、mAP@0.5，并用 `model.info()` 读取参数量与 GFLOPs。由于显存为 6 GB，640 输入下 batch 固定为 8，未做梯度累积。

### 3.4 过程校验

| 检查项 | 方法 | 结果 |
| --- | --- | --- |
| 输出形状 | 输入 1×3×64×64 | 1×16×32×32 ✅ |
| 无损重排 | 重排后做反变换 | max error = 0.0 ✅ |
| 单像素保留 | 奇数坐标脉冲 | stride-2 丢失；SPD 保留 ✅ |
| 模型构建 | YOLOv10n-SPDConv 配置 | 构建与前向通过 ✅ |
| 参数一致性 | 最小实现 vs 实验记录 | 3.130 M vs 3.69 M，差异已说明 ⚠️ |

### 3.5 实验设置

| 项目 | 设置 |
| --- | --- |
| 基线 | YOLOv10n（官方配置，从头训练，不加载预训练权重） |
| 复现模块 | SPDConv 替换 P2/P3/P4 三处下采样，P5 与颈部保留 SCDown |
| 数据集 | Football Player Detection：train 10,308 / val 972 / test 520 张，2 类 |
| 输入 | 640×640；原始图像 1280×1280 |
| 训练 | 60 轮，batch 8，lr0 0.001，不启用早停，混合精度 |
| 硬件 | RTX 3060 Laptop（6 GB）、i7-11800H、16 GB RAM |
| 指标 | P、R、mAP@0.5（整体与 football 类别）、参数量、GFLOPs |

## 4. 复现结果

| 配置 | P | R | mAP@0.5 | football mAP@0.5 | 参数/M | GFLOPs |
| --- | --- | --- | --- | --- | --- | --- |
| YOLOv10n（基线） | 0.778 | 0.704 | 0.748 | 0.554 | 2.70 | 8.4 |
| + SPDConv（复现） | 0.898 | 0.682 | 0.775 | 0.604 | 3.69 | 10.7 |

![图1 基线与 +SPDConv 的整体/足球类别 mAP@0.5](figures/spd_acc.png)

*图1　基线与 +SPDConv 的整体/足球类别 mAP@0.5*

![图2 参数与 GFLOPs](figures/spd_cost.png)

*图2　参数与 GFLOPs：SPD-Conv 以计算上升换取小目标精度*

![图3 P/R 变化](figures/spd_pr.png)

*图3　P/R 变化：精确率提升，召回率小幅下降*

结果解读：

- 整体 mAP@0.5 提升 0.027（约 3.6%），足球类别提升 0.050（约 9.0%），增益集中在足球小目标，方向与 SPD-Conv 的动机一致。
- 精确率由 0.778 升至 0.898，召回率由 0.704 降至 0.682：细节保留使弱响应更易被确认，但通道扩张也带来更多高置信误检。
- 参数量增加约 0.99 M，GFLOPs 增加 2.3，说明"无损下采样"并不免费。

## 5. 与原论文对照

| 维度 | 原论文（SPD-Conv） | 本次复现 |
| --- | --- | --- |
| 任务/数据 | 低分辨率图像分类与小目标检测，含 COCO 等基准 | 仅检测；Football Player Detection |
| 基线 | YOLOv5 系列 / ResNet | YOLOv10n |
| 结论 | SPD 层在低分辨率与小目标上稳定提升，可替代步幅卷积与池化 | 足球类别 +0.050，整体 +0.027，方向一致 |
| 代价 | 通道扩张带来参数与计算上升 | 参数 +0.99 M，GFLOPs +2.3 |

可对照的部分是方法有效性的方向：小目标受益、复杂度上升，在两项工作中一致。不可直接对齐的部分是数据集、基线、输入分辨率与评价协议均不同，绝对数值没有可比性，因此本报告只做趋势对照，不宣称复现原论文的 COCO 指标。

## 6. 偏差与失败分析

1. **数据集差异是最大偏差源。** COCO 的小目标定义（面积小于 32²）与足球场景不同，且足球类别样本极少（测试集仅 145 个实例），指标置信区间较宽。
2. **实现参数存在差异。** 实验记录的 +SPDConv 为 3.69 M，而仓库最小实现构建结果为 3.130 M（基线 2.776 M），差异来自 SPD 后卷积的通道与核配置。本报告的训练指标以实验记录为准，未用最小实现的数值替换。
3. **单次训练。** 每组配置仅训练一次，未做多随机种子，无法给出均值与方差；这会放大 ±0.005 量级的波动，与课程预算一致。
4. **分类实验未复现。** 原论文的图像分类实验未复现，只复现了检测侧的核心机制；这限制了对"低分辨率图像"结论的完整验证。
5. **训练预算固定。** 所有模型均为 60 轮、同一学习率，未针对 SPD 版单独调参，既可能低估其潜力，也可能因通道扩张而提前收敛。

## 7. 结论

SPD-Conv 的核心机制——以空间到深度重排替代步幅下采样——在足球小目标上复现出与原论文同向的增益：足球类别 mAP@0.5 提升 0.050，整体提升 0.027；代价是参数与计算上升，方法有效但并非免费。

工程上，将 SPDConv 限制在 P2–P4、深层保留轻量下采样，是在精度与开销之间较合理的折中。后续工作应补做 3–5 个随机种子的重复实验，在相同 GFLOPs 预算下与基线比较，并补充 mAP@0.5:0.95 与小目标 AP（AP_S）的分层报告。

## 文件结构

```text
AT3/
├── 02-SPD-Conv技术复现.md      # 本报告
├── figures/                     # 结果图
│   ├── spd_acc.png
│   ├── spd_cost.png
│   └── spd_pr.png
└── minimal_spdconv/             # 最小复现代码
    ├── spdconv.py
    ├── README.md
    └── requirements.txt
```

## 参考文献

[1] Sunkara R, Luo T. No More Strided Convolutions or Pooling: A New CNN Building Block for Low-Resolution Images and Small Objects[C]//ECML PKDD. 2022.

[2] Wang A, Chen H, Liu L, et al. YOLOv10: Real-Time End-to-End Object Detection[C]//NeurIPS. 2024: 107984-108011.

[3] Chen J, Kao S H, He H, et al. Run, Don't Walk: Chasing Higher FLOPS for Faster Neural Networks[C]//CVPR. 2023.

[4] Iasaad Panwhar. Football Player Detection Dataset[EB/OL]. Kaggle, https://www.kaggle.com/datasets/iasadpanwhar/football-player-detection-yolov8.
