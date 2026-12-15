# -*- coding: utf-8 -*-
"""四个模型，各管一件事，不要混着写：
  TideLSTM   双向时序补全（P1 主模型，多站 + 协变量）
  TideAE     一维自编码器（P1 异常检测，只用"好数据"训练，异常点重构误差大）
  UNet2d     格点场重构（P2 主模型，带掩膜输入）
  NoneMLP    无物理约束的对照网络（给 P4 PINN 留的口子，这里先用不到）
"""
from __future__ import annotations

import torch
import torch.nn as nn


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------- P1 补全
class TideLSTM(nn.Module):
    """输入 (B,T,C)，输出 (B,T,1)。

    双向是关键：补全是"事后"任务，缺一段时可以同时用前文和后文。
    如果目标是实时预警，必须换成单向（因果）版本，指标会明显变差 ——
    这个对比就是"能不能上线"的答案，而不是靠嘴说。
    """

    def __init__(self, n_ch: int, hidden: int = 128, layers: int = 2,
                 bidir: bool = True, dropout: float = 0.1, out_dim: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(n_ch, hidden, layers, batch_first=True,
                            bidirectional=bidir, dropout=dropout if layers > 1 else 0.0)
        d = 2 if bidir else 1
        self.head = nn.Sequential(nn.LayerNorm(hidden * d),
                                  nn.Linear(hidden * d, hidden // 2), nn.GELU(),
                                  nn.Linear(hidden // 2, out_dim))
        self.out_dim = out_dim

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.head(h)


# ---------------------------------------------------------------- P1 异常
class TideAE(nn.Module):
    """1D 卷积自编码：把窗口压到低维再还原。

    刻意不用 LSTM 做 AE —— 卷积核的感受野固定，重构误差的"时域局部性"更好解释：
    异常点会让它周围几个点的误差同时抬高，看热力图时一眼能定位。
    """

    def __init__(self, latent: int = 16, ch: int = 32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(1, ch, 7, padding=3), nn.GELU(),
            nn.Conv1d(ch, ch * 2, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv1d(ch * 2, latent, 5, stride=2, padding=2), nn.GELU(),
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(latent, ch * 2, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose1d(ch * 2, ch, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv1d(ch, 1, 7, padding=3),
        )

    def forward(self, x):                    # x: (B,T)
        z = self.enc(x.unsqueeze(1))
        return self.dec(z).squeeze(1)        # (B,T)


# ---------------------------------------------------------------- P2 空间重构
class DoubleConv(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.GELU(),
            nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class UNet2d(nn.Module):
    """小号 UNet：(B,C,H,W) -> (B,1,H,W)。

    skip 连接在这里不是"提点数的技巧"，而是物理上的必需品：
    重构缺测区时，网络必须把未遮挡区的高频梯度（锋面、涡旋边缘）原样搬到洞里，
    纯编码-解码会把它们抹平。
    """

    def __init__(self, n_ch: int = 2, base: int = 32, depth: int = 3, skip: bool = True,
                 up_mode: str = "conv_transpose"):
        super().__init__()
        self.skip = skip
        chs = [base * 2 ** i for i in range(depth + 1)]
        self.down = nn.ModuleList()
        c = n_ch
        for ch in chs[:-1]:
            self.down.append(DoubleConv(c, ch))
            c = ch
        self.mid = DoubleConv(chs[-2], chs[-1])
        self.pool = nn.MaxPool2d(2)
        c = chs[-1]                     # 上采样从这里往下走，别沿用 down 循环结束时的小通道数
        # up_mode = "conv_transpose" 时保持原来的结构（老权重还能直接 load）；
        # "bilinear" 则用双线性插值 + 1×1 卷积替代转置卷积。
        # 动机：转置卷积在 0.25° 粗网格上会留下棋盘格，实测重建图的梯度误差比 Laplace 还大。
        self.up_mode = up_mode
        self.up = nn.ModuleList()
        self.upc = nn.ModuleList()
        self.upb = nn.ModuleList()
        for ch in reversed(chs[:-1]):
            if up_mode == "conv_transpose":
                self.up.append(nn.ConvTranspose2d(c, ch, 2, stride=2))
            else:
                self.upb.append(nn.Conv2d(c, ch, 1))
            self.upc.append(DoubleConv(ch * (2 if skip else 1), ch))
            c = ch
        self.out = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        skips = []
        for d in self.down:
            x = d(x)
            skips.append(x)
            x = self.pool(x)
        x = self.mid(x)
        for k, (c, s) in enumerate(zip(self.upc, reversed(skips))):
            if self.up_mode == "conv_transpose":
                x = self.up[k](x)
            else:
                x = nn.functional.interpolate(x, size=s.shape[-2:], mode="bilinear",
                                              align_corners=False)
                x = self.upb[k](x)
            if x.shape[-2:] != s.shape[-2:]:
                x = nn.functional.interpolate(x, size=s.shape[-2:], mode="nearest")
            x = c(torch.cat([x, s], 1) if self.skip else x)
        return self.out(x)