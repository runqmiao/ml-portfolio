# -*- coding: utf-8 -*-
"""P2 第 3 步：训练 UNet 做海温场重构。

和 P1 完全同构的思路：
  * 考卷由遮挡生成器决定，训练/验证/测试用不同种子；
  * 损失只在"被遮挡且是海洋"的格点上算（掩膜损失），陆地永不参与；
  * 输入带掩码通道，否则网络分不清"这里海温是 0°C"和"这里没观测"。

用法：
    python p2_SST重构/03_训练.py                 # 标准版（带 skip）
    python p2_SST重构/03_训练.py --ablate-noskip # 去掉 skip 连接，做消融
    python p2_SST重构/03_训练.py --temporal      # 额外输入前一天场（时空重构）
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import DATA_PROC, SEED
from src.models import UNet2d, pick_device
from src.sst_pipe import load, make_input, sample_mask, split_and_norm

torch.manual_seed(SEED)
np.random.seed(SEED)


class FieldDataset(Dataset):
    def __init__(self, d, sl, n_per_epoch, temporal=False):
        self.d = d
        self.sl = sl
        self.n = n_per_epoch
        self.temporal = temporal
        self.ocean = d["ocean"]

    def __len__(self):
        return self.n

    def __getitem__(self, _):
        d = self.d
        rng = np.random.default_rng()
        i = int(rng.integers(max(self.sl.start, 1), self.sl.stop))
        h, w = self.ocean.shape
        kind = "patch" if rng.random() < 0.7 else "stripe"
        frac = float(rng.choice([0.10, 0.15, 0.20, 0.30]))
        m = sample_mask(kind, h, w, frac, rng) & self.ocean

        doy = (i % 365)
        x = make_input(d["z"][i], self.ocean, m, doy=doy)
        if self.temporal:
            x = np.concatenate([x, d["z"][i - 1][None]], axis=0)
        y = d["z"][i][None]
        lm = (m)[None].astype("float32")
        return (torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(lm))


def grad_loss(p, y, m):
    """洞内梯度差 (Sobel 简化版)。

    为什么要它：只压 L1，网络最优解是"把洞填成周围平均值"——场值误差很小，
    但锋面被抹成一片平滑，实测梯度误差比 Laplace 插值还大。加这一项是明码标价地说
    "我要的不是平均对，是形状对"。
    """
    ex = (p[..., :, 1:] - p[..., :, :-1]) - (y[..., :, 1:] - y[..., :, :-1])
    ey = (p[..., 1:, :] - p[..., :-1, :]) - (y[..., 1:, :] - y[..., :-1, :])
    mx = m[..., :, 1:] * m[..., :, :-1]
    my = m[..., 1:, :] * m[..., :-1, :]
    return (torch.abs(ex) * mx).sum() / mx.sum().clamp_min(1) + \
           (torch.abs(ey) * my).sum() / my.sum().clamp_min(1)


def run_epoch(model, dl, opt, dev, gw=0.0):
    tr = opt is not None
    model.train(tr)
    tot, cnt = 0.0, 0
    for x, y, m in dl:
        x, y, m = x.to(dev), y.to(dev), m.to(dev)
        p = model(x)
        loss = (torch.abs(p - y) * m).sum() / m.sum().clamp_min(1)   # 掩膜 L1
        if gw > 0:
            loss = loss + gw * grad_loss(p, y, m)
        if tr:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        tot += float(loss) * len(x); cnt += len(x)
    return tot / max(cnt, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ablate-noskip", action="store_true")
    ap.add_argument("--temporal", action="store_true")
    ap.add_argument("--upsample", choices=["conv_transpose", "bilinear"], default="conv_transpose")
    ap.add_argument("--grad-weight", type=float, default=0.0)
    a = ap.parse_args()

    d = split_and_norm(load())
    tr, va, te = d["split"]
    n_ch = 5 if a.temporal else 4
    tag = "noskip" if a.ablate_noskip else ("temporal" if a.temporal else "base")
    if a.upsample == "bilinear" or a.grad_weight > 0:
        tag = "improved"

    tr_ds = FieldDataset(d, tr, n_per_epoch=2000, temporal=a.temporal)
    va_ds = FieldDataset(d, va, n_per_epoch=300, temporal=a.temporal)
    tl = DataLoader(tr_ds, batch_size=a.bs, shuffle=True, drop_last=True)
    vl = DataLoader(va_ds, batch_size=a.bs, shuffle=False)

    dev = pick_device()
    model = UNet2d(n_ch=n_ch, base=a.base, depth=3, skip=not a.ablate_noskip,
                   up_mode=a.upsample).to(dev)
    print(f"tag={tag}  通道={n_ch}  参数={sum(p.numel() for p in model.parameters())/1e6:.2f}M  设备={dev}")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    best, hist, t0 = 1e9, [], time.time()
    for ep in range(a.epochs):
        ltr = run_epoch(model, tl, opt, dev, a.grad_weight)
        lva = run_epoch(model, vl, None, dev)
        sched.step()
        hist.append((ep, ltr, lva))
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  epoch {ep+1:02d}  train {ltr:.4f}  val {lva:.4f}  {time.time()-t0:.0f}s", flush=True)
        if lva < best - 1e-5:
            best = lva
            torch.save({"sd": model.state_dict(), "n_ch": n_ch, "base": a.base,
                        "skip": not a.ablate_noskip, "tag": tag,
                        "up_mode": a.upsample, "grad_weight": a.grad_weight},
                       DATA_PROC / f"p2_unet_{tag}.pt")

    np.savetxt(DATA_PROC / f"p2_训练曲线_{tag}.csv", np.array(hist),
               delimiter=",", header="epoch,train,val", comments="")
    # 把验证损失的物理含义说清楚：标准化单位 × sd 就是 °C
    print(f"最优 val L1 {best:.4f} ≈ {best*d['sd']:.3f} °C")


if __name__ == "__main__":
    main()