# -*- coding: utf-8 -*-
"""Minimal, self-contained reproduction of SPD-Conv.

This script implements the SPD-Conv building block and three checks:

1. Shape: (B, C, H, W) -> (B, C2, H/2, W/2)
2. Lossless: the space-to-depth rearrangement can be inverted exactly
3. Retention: a single-pixel impulse at an odd coordinate survives SPD,
   while a stride-2 convolution drops it
4. Cost: SPD-Conv vs. SCDown (the lightweight downsampling used by YOLOv10)

Run:
    pip install torch
    python spdconv.py
"""

import torch
import torch.nn as nn


def autopad(k, p=None, d=1):
    """Pad to 'same' shape (copied from Ultralytics for a standalone demo)."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class SPDConv(nn.Module):
    """Space-to-depth convolution.

    Rearranges (B, C, H, W) to (B, 4C, H/2, W/2) without discarding any
    value, then applies a non-strided convolution to map channels.
    """

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.spd = nn.Sequential(
            nn.Conv2d(4 * c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU() if act is True else act if isinstance(act, nn.Module) else nn.Identity(),
        )

    def forward(self, x):
        x = torch.cat(
            (x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]),
            dim=1,
        )
        return self.spd(x)


class SCDown(nn.Module):
    """Lightweight downsampling used in YOLOv10: depthwise + pointwise."""

    def __init__(self, c1, c2):
        super().__init__()
        self.cv1 = nn.Conv2d(c1, c1, 3, 2, 1, groups=c1, bias=False)
        self.cv2 = nn.Conv2d(c1, c2, 1, 1, bias=False)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.cv2(self.cv1(x)))


def spd_rearrange(x):
    """Pure space-to-depth rearrangement (no parameters)."""
    return torch.cat(
        (x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]),
        dim=1,
    )


def spd_inverse(y):
    """Exact inverse of spd_rearrange."""
    b, c4, h, w = y.shape
    c = c4 // 4
    out = torch.empty(b, c, h * 2, w * 2, dtype=y.dtype)
    out[..., ::2, ::2] = y[:, 0:c]
    out[..., 1::2, ::2] = y[:, c:2 * c]
    out[..., ::2, 1::2] = y[:, 2 * c:3 * c]
    out[..., 1::2, 1::2] = y[:, 3 * c:4 * c]
    return out


def count_params(module):
    return sum(p.numel() for p in module.parameters())


def main():
    torch.manual_seed(0)

    print("=" * 62)
    print("SPD-Conv minimal reproduction")
    print("=" * 62)

    # 1) shape
    x = torch.randn(1, 3, 64, 64)
    block = SPDConv(3, 16, k=1)
    y = block(x)
    print(f"[1] shape: {tuple(x.shape)} -> {tuple(y.shape)}  (2x downsample)")

    # 2) lossless rearrangement
    z = spd_rearrange(x)
    restored = spd_inverse(z)
    diff = (restored - x).abs().max().item()
    print(f"[2] lossless: max|inverse(spd(x)) - x| = {diff:.1f}  (exact reconstruction)")

    # 3) impulse retention
    impulse = torch.zeros(1, 1, 8, 8)
    impulse[0, 0, 1, 1] = 1.0  # odd coordinate
    stride_conv = nn.Conv2d(1, 1, 1, stride=2, bias=False)
    with torch.no_grad():
        stride_conv.weight.fill_(1.0)
    r_stride = stride_conv(impulse).max().item()
    r_spd = spd_rearrange(impulse).max().item()
    print(f"[3] impulse at (1,1): stride-2 conv max={r_stride:.1f} (lost); "
          f"SPD max={r_spd:.1f} (kept)")

    # 4) cost vs SCDown at 80x80, 64 -> 128
    c1, c2, h = 64, 128, 80
    spd = SPDConv(c1, c2, k=1)
    scdown = SCDown(c1, c2)
    spd_macs = 4 * c1 * c2 * (h // 2) * (h // 2)
    sc_macs = 9 * c1 * (h // 2) * (h // 2) + c1 * c2 * (h // 2) * (h // 2)
    print(f"[4] {h}x{h}, {c1}->{c2}:")
    print(f"    SPD-Conv : {count_params(spd)/1e3:.2f} K params, {spd_macs/1e6:.2f} M MACs")
    print(f"    SCDown   : {count_params(scdown)/1e3:.2f} K params, {sc_macs/1e6:.2f} M MACs")
    print("=" * 62)


if __name__ == "__main__":
    main()
