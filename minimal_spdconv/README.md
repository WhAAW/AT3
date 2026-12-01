# SPD-Conv 最小复现

本目录是 AT3-② 的最小复现代码，只保留 SPD-Conv 的核心机制，不需要完整 YOLOv10 仓库即可运行。

## 运行

```bash
pip install torch
python spdconv.py
```

CPU 即可运行，约数秒。

## 复现内容

`spdconv.py` 包含三部分：

1. `SPDConv`：空间到深度重排 + 非步幅卷积的最小实现，可直接参考或移植。
2. `spd_rearrange / spd_inverse`：验证重排是可逆的，证明下采样过程没有丢弃像素。
3. `SCDown`：YOLOv10 中的轻量下采样，用于对比 SPD-Conv 的参数与计算代价。

脚本输出四项检查：

```text
[1] shape: (1, 3, 64, 64) -> (1, 16, 32, 32)  (2x downsample)
[2] lossless: max|inverse(spd(x)) - x| = 0.0  (exact reconstruction)
[3] impulse at (1,1): stride-2 conv max=0.0 (lost); SPD max=1.0 (kept)
[4] 80x80, 64->128:
    SPD-Conv : 33.02 K params, 52.43 M MACs
    SCDown   : 8.77 K params, 14.03 M MACs
```

## 与完整实验的关系

最小代码只验证机制：形状、无损重排、单像素保留与计算代价。

完整的 YOLOv10n 对照实验（P2–P4 替换 + 训练 60 轮 + 测试集指标）见
[`../02-SPD-Conv技术复现.md`](../02-SPD-Conv技术复现.md)，结果图位于 `../figures/`。
