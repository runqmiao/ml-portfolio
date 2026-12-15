# -*- coding: utf-8 -*-
"""P1 第 4 步：训练双向 LSTM 补全器。

设计要点（每一条都对应一个能在面试里被追问的点）：
  1. 目标是「补洞」不是「预报」：输入里带缺口位置(掩码通道)，输出整段水位，损失只算在洞里。
  2. 把**调和分析预测**作为输入通道（物理先验）。潮汐本身可解析预报，网络只需学残差；
     去掉这个通道，模型就得从零拟合一条正弦，长缺口上会输给调和基线。
  3. 每个样本随机挑一个站当目标站，其余站当协变量 —— 一个模型服务 8 站，
     "多站 vs 单站"才是同一份权重、同一份数据下的干净对比。
  4. 归一化统计量只从训练段算，推理时沿用。

用法：
    python p1_潮位补全/04_训练.py --mode multi
    python p1_潮位补全/04_训练.py --mode single   # 只用目标站自己
    python p1_潮位补全/04_训练.py --mode causal   # 单向，只能看前文（模拟实时）
    python p1_潮位补全/04_训练.py --mode noharm   # 去掉调和先验，做消融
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
from src.models import TideLSTM, pick_device
from src.splits import mixed_mask
from src.tide_pipe import (L, attach_basin, attach_harmonic, attach_spatial, build_arrays,
                           load_all, make_x)

torch.manual_seed(SEED)
np.random.seed(SEED)

MODE_KW = {                      # mode -> (bidir, single_station, use_harmonic)
    "multi": (True, False, True),
    "single": (True, True, True),
    "causal": (False, False, True),
    "noharm": (True, False, False),
    # 在 noharm 基础上加 6 个 NCEP 空间通道（环域风 u/v/风速、气压梯度、风应力旋度）
    "noharm_sp": (True, False, False),
    # 单站 + 空间场：用来检验"空间场的信息是否已被邻站水位代理"
    "single_sp": (True, True, False),
    # 单站、无调和、无空间场：single_sp 的严格对照（只差"有没有空间场"）
    "single_nh": (True, True, False),
    # 3.19：不做空间场，改加大尺度海平面代理（Kwajalein/Wake 亚潮余水位 + ONI）
    "noharm_basin": (True, False, False),
    "single_basin": (True, True, False),
}
SP_MODES = {"noharm_sp", "single_sp"}
BASIN_MODES = {"noharm_basin", "single_basin"}


class GapDataset(Dataset):
    """每个样本 = 一段窗口 + 一个随机目标站 + 一个随机缺口。"""

    def __init__(self, bundle, sl: slice, n_per_epoch: int = 4000, single: bool = False,
                 use_harm: bool = True, use_sp: bool = False, use_basin: bool = False,
                 win_len: int = L):
        self.b = bundle
        self.use_harm = use_harm
        self.use_sp = use_sp
        self.use_basin = use_basin
        self.sl = sl
        self.n = n_per_epoch
        self.single = single
        self.L = win_len
        self.S = bundle["z"].shape[1]
        self.len = sl.stop - sl.start

    def __len__(self):
        return self.n

    def __getitem__(self, _):
        rng = np.random.default_rng()
        i0 = self.sl.start + int(rng.integers(0, max(1, self.len - self.L)))
        tgt = int(rng.integers(0, self.S))
        other = [s for s in range(self.S) if s != tgt] if not self.single else []
        x = make_x(self.b, i0, i0 + self.L, tgt, other,
                   use_harm=self.use_harm, use_sp=self.use_sp, use_basin=self.use_basin)

        z = self.b["z"][i0:i0 + self.L, tgt].copy()
        obs = self.b["obs"][i0:i0 + self.L, tgt]
        gap = mixed_mask(self.L, rng)

        x[:, 0] = np.where(gap, 0.0, x[:, 0])       # 缺口处：观测值抹掉
        x[:, 1] = np.where(gap, 0.0, x[:, 1])       # 缺口处：掩码置 0
        y = z
        m = (gap & (obs > 0.5)).astype("float32")   # 只在"本来有真值"的位置算损失
        return (torch.from_numpy(x.astype("float32")),
                torch.from_numpy(y.astype("float32")).unsqueeze(-1),
                torch.from_numpy(m))


def residual_forward(model, x, use_harm):
    """网络只输出「对调和预测的修正量」。

    潮汐的 90% 以上是可解析预报的，直接回归绝对水位等于让网络重复学一遍正弦，
    既慢又不准。加一条恒等旁路 p = h + f(x)，网络的任务从"拟合整条曲线"退化成"拟合几厘米的残差"，
    这也是为什么训练几十个 epoch 就能超过纯调和基线。
    """
    p = model(x)
    if use_harm and x.shape[-1] > 2:
        # 注意是 x[:, :, 2:3]：在 (B,T,C) 上 x[:, 2:3] 取到的是"第 2 个时间步"，
        # 会被广播成整段常数，loss 直接卡在 20+ 不动 —— 这个错很难从 loss 曲线看出来。
        p = p + x[:, :, 2:3]
    return p


def run_epoch(model, dl, opt=None, dev=None, use_harm=True):
    tr = opt is not None
    model.train(tr)
    tot, cnt = 0.0, 0
    for x, y, m in dl:
        x, y, m = x.to(dev), y.to(dev), m.to(dev)
        p = residual_forward(model, x, use_harm)
        w = m.unsqueeze(-1)
        loss = (((p - y) ** 2) * w).sum() / w.sum().clamp_min(1)
        if tr:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        tot += float(loss) * len(x); cnt += len(x)
    return tot / max(cnt, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="multi", choices=list(MODE_KW))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    # 同一个配置换种子重训，是拿"模型间离散度"当不确定性来源的便宜办法（5 个种子集成）
    ap.add_argument("--seed", type=int, default=SEED)
    # 上下文长度：默认 240h（10 天）。3.20 用它检验"更长的记忆有没有用"
    ap.add_argument("--L", type=int, default=L)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    tag = a.mode if a.seed == SEED else f"{a.mode}_s{a.seed}"
    if a.L != L:                       # 换窗口长度的实验必须单独落盘，否则会覆盖 L=240 的主模型
        tag += f"_L{a.L}"

    bidir, single, use_harm = MODE_KW[a.mode]
    d = load_all()
    tr, va, te = d["split"]
    if use_harm:
        d = attach_harmonic(d)
    use_sp = a.mode in SP_MODES
    if use_sp:
        d = attach_spatial(d)
    use_basin = a.mode in BASIN_MODES
    if use_basin:
        d = attach_basin(d)
    bundle = build_arrays(d)

    train_ds = GapDataset(bundle, tr, n_per_epoch=a.bs * 60, single=single,
                          use_harm=use_harm, use_sp=use_sp, use_basin=use_basin, win_len=a.L)
    val_ds = GapDataset(bundle, va, n_per_epoch=a.bs * 12, single=single,
                        use_harm=use_harm, use_sp=use_sp, use_basin=use_basin, win_len=a.L)
    tl = DataLoader(train_ds, batch_size=a.bs, shuffle=True, drop_last=True)
    vl = DataLoader(val_ds, batch_size=a.bs, shuffle=False)

    dev = pick_device()
    n_ch = train_ds[0][0].shape[1]
    model = TideLSTM(n_ch, hidden=a.hidden, layers=a.layers, bidir=bidir).to(dev)
    print(f"mode={a.mode}  通道={n_ch}  参数={sum(p.numel() for p in model.parameters())/1e3:.1f}k  设备={dev}")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    best, bad, hist, t0 = 1e9, 0, [], time.time()
    for ep in range(a.epochs):
        ltr = run_epoch(model, tl, opt, dev, use_harm)
        lva = run_epoch(model, vl, None, dev, use_harm)
        sched.step()
        hist.append((ep, ltr, lva))
        print(f"  epoch {ep+1:02d}  train {ltr:.4f}  val {lva:.4f}   {time.time()-t0:.0f}s", flush=True)
        if lva < best - 1e-5:
            best, bad = lva, 0
            torch.save({"sd": model.state_dict(), "n_ch": n_ch, "mode": a.mode,
                        "use_harm": use_harm, "use_sp": use_sp, "use_basin": use_basin,
                        "hidden": a.hidden, "layers": a.layers, "L": a.L,
                        "sids": d["sids"], "residual": use_harm, "seed": a.seed},
                       DATA_PROC / f"p1_lstm_{tag}.pt")
        else:
            bad += 1
            if bad >= 6:
                print("  早停")
                break

    np.savetxt(DATA_PROC / f"p1_训练曲线_{tag}.csv", np.array(hist),
               delimiter=",", header="epoch,train,val", comments="")
    print(f"最优 val MSE {best:.4f} -> {DATA_PROC/f'p1_lstm_{tag}.pt'}")


if __name__ == "__main__":
    main()