# -*- coding: utf-8 -*-
"""Fourier Neural Operator (2D) —— 用于「粗分辨率场 → 细分辨率场」的算子学习。

参考：Li et al. 2021, Fourier Neural Operator for Parametric PDEs。
实现要点：在最后两个空间维做 rfft2，只保留低频模态做复数线性变换，再 irfft 回物理空间，
加上逐点 1x1 卷积（等价于局部残差连接）。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    def __init__(self, in_ch, out_ch, modes1, modes2):
        super().__init__()
        self.in_ch, self.out_ch = in_ch, out_ch
        self.modes1, self.modes2 = modes1, modes2
        scale = 1.0 / (in_ch * out_ch)
        self.w = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2, dtype=torch.cfloat))

    def forward(self, x):
        B, C, H, W = x.shape
        xf = torch.fft.rfft2(x, norm="ortho")
        m1 = min(self.modes1, H // 2)
        m2 = min(self.modes2, W // 2 + 1)
        out = torch.zeros(B, self.out_ch, H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
        out[:, :, :m1, :m2] = torch.einsum("bcmn,comn->bomn", xf[:, :, :m1, :m2], self.w[:, :, :m1, :m2])
        return torch.fft.irfft2(out, s=(H, W), norm="ortho")


class FNOBlock(nn.Module):
    def __init__(self, width, modes1, modes2):
        super().__init__()
        self.spec = SpectralConv2d(width, width, modes1, modes2)
        self.w = nn.Conv2d(width, width, 1)

    def forward(self, x):
        return F.gelu(self.spec(x) + self.w(x))


class FNO2d(nn.Module):
    def __init__(self, in_ch, out_ch=1, width=32, modes1=24, modes2=12, n_layers=4):
        super().__init__()
        self.lift = nn.Conv2d(in_ch, width, 1)
        self.blocks = nn.ModuleList([FNOBlock(width, modes1, modes2) for _ in range(n_layers)])
        self.proj = nn.Sequential(nn.Conv2d(width, 96, 1), nn.GELU(), nn.Conv2d(96, out_ch, 1))

    def forward(self, x):
        x = self.lift(x)
        for b in self.blocks:
            x = b(x)
        return self.proj(x)


class UNet2d(nn.Module):
    """对照基线：同量级参数的卷积 U-Net。"""

    def __init__(self, in_ch, out_ch=1, base=32):
        super().__init__()

        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(4, o), nn.GELU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(4, o), nn.GELU())

        self.e1 = blk(in_ch, base)
        self.e2 = blk(base, base * 2)
        self.e3 = blk(base * 2, base * 4)
        self.d2 = blk(base * 4 + base * 2, base * 2)
        self.d1 = blk(base * 2 + base, base)
        self.out = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        x1 = self.e1(x)
        x2 = self.e2(F.avg_pool2d(x1, 2))
        x3 = self.e3(F.avg_pool2d(x2, 2))
        u2 = self.d2(torch.cat([F.interpolate(x3, size=x2.shape[-2:], mode="bilinear", align_corners=False), x2], 1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=x1.shape[-2:], mode="bilinear", align_corners=False), x1], 1))
        return self.out(u1)


class ColumnNet1d(nn.Module):
    """列式共享权重网络（对标 StotNet 的"逐点共享权重"思路）。

    把 x 当 batch，只在垂向做 1D 卷积：参数沿 x 完全共享，网络不认识水平位置，
    水平结构只能来自输入本身。用来检验"水平混合到底是不是必需"。
    """

    def __init__(self, in_ch, out_ch=1, width=64):
        super().__init__()
        self.c1 = nn.Conv1d(in_ch, width, 5, padding=2)
        self.c2 = nn.Conv1d(width, width, 5, padding=2)
        self.c3 = nn.Conv1d(width, width, 3, padding=1)
        self.n1 = nn.GroupNorm(4, width)
        self.n2 = nn.GroupNorm(4, width)
        self.n3 = nn.GroupNorm(4, width)
        self.out = nn.Conv1d(width, out_ch, 3, padding=1)

    def forward(self, x):
        B, C, NX, NZ = x.shape
        h = x.permute(0, 2, 1, 3).reshape(B * NX, C, NZ)
        h = F.gelu(self.n1(self.c1(h)))
        h = F.gelu(self.n2(self.c2(h)))
        h = F.gelu(self.n3(self.c3(h)))
        h = self.out(h)
        return h.reshape(B, NX, -1, NZ).permute(0, 2, 1, 3)
