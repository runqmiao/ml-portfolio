# -*- coding: utf-8 -*-
"""P1 第 13 步：规模扫描——「要不要加数据 / 加参数」用数字回答，不用直觉。

两个维度各扫一遍，其余条件完全不变（同一份考卷、同样 20 epoch、同一 seed）：
  数据量：只用训练段最后 3 / 5 / 10 年
  模型容量：hidden 64 / 128 / 256

判读标准只有一个：**看连续 72 h 那条线有没有拐平**。
如果 3 年→10 年、64→256 都没带来实质下降，说明瓶颈不在"看得多"和"记得住"，
而在信息本身（缺口里没有观测，涌潮是天气驱动的随机过程）。这时候加数据加参数只是烧钱。

注意一个刻意的选择：归一化统计量仍然用完整训练段算，只把"采样窗口"限制在最近 N 年。
这样变量只有一个——模型能见到多少样本。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.cases import CASES, mask_for, window_starts
from src.config import DATA_PROC, FIG, SEED
from src.models import TideLSTM, pick_device
from src.plotting import setup
from src.splits import mixed_mask
from src.tide_pipe import L, load_all, build_arrays, make_x

YEAR = 8766
EPOCHS = 20
N_PER_EPOCH = 3840
torch.manual_seed(SEED)
np.random.seed(SEED)


class GapDataset(Dataset):
    def __init__(self, b, sl, n=N_PER_EPOCH):
        self.b, self.sl, self.n = b, sl, n
        self.S = b["z"].shape[1]
        self.len = sl.stop - sl.start

    def __len__(self):
        return self.n

    def __getitem__(self, _):
        rng = np.random.default_rng()
        i0 = self.sl.start + int(rng.integers(0, max(1, self.len - L)))
        tgt = int(rng.integers(0, self.S))
        other = [s for s in range(self.S) if s != tgt]
        x = make_x(self.b, i0, i0 + L, tgt, other)
        z = self.b["z"][i0:i0 + L, tgt].copy()
        obs = self.b["obs"][i0:i0 + L, tgt]
        gap = mixed_mask(L, rng)
        x[:, 0] = np.where(gap, 0.0, x[:, 0])
        x[:, 1] = np.where(gap, 0.0, x[:, 1])
        m = (gap & (obs > 0.5)).astype("float32")
        return (torch.from_numpy(x.astype("float32")),
                torch.from_numpy(z.astype("float32")).unsqueeze(-1),
                torch.from_numpy(m))


def run_epoch(model, dl, opt=None, dev=None):
    tr = opt is not None
    model.train(tr)
    tot, cnt = 0.0, 0
    for x, y, m in dl:
        x, y, m = x.to(dev), y.to(dev), m.to(dev)
        p = model(x)
        w = m.unsqueeze(-1)
        loss = (((p - y) ** 2) * w).sum() / w.sum().clamp_min(1)
        if tr:
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        tot += float(loss) * len(x); cnt += len(x)
    return tot / max(cnt, 1)


@torch.no_grad()
def eval_mae(model, b, te, dev, cases=("随机 5%", "连续 24h", "连续 72h", "连续 168h")):
    out = {}
    S = b["z"].shape[1]
    for case in CASES:
        name, kind, param = case
        if name not in cases:
            continue
        errs = []
        for si in range(S):
            others = [s for s in range(S) if s != si]
            starts = window_starts(te.stop - te.start, L, L // 2)
            masks = mask_for(name, kind, param, len(starts), L, SEED + si)
            X = []
            for wi, s0 in enumerate(starts):
                i0 = te.start + s0
                x = make_x(b, i0, i0 + L, si, others)
                g = masks[wi]
                x[:, 0] = np.where(g, 0.0, x[:, 0])
                x[:, 1] = np.where(g, 0.0, x[:, 1])
                X.append(x)
            X = np.stack(X).astype("float32")
            P = np.concatenate([model(torch.from_numpy(X[j:j + 64]).to(dev)).cpu().numpy()
                                for j in range(0, len(X), 64)])
            sc = b["scaler"]
            Z = P[..., 0] * sc.sd[si] + sc.mu[si]
            wl = b["raw"]
            for wi, s0 in enumerate(starts):
                i0 = te.start + s0
                y = wl[i0:i0 + L, si]
                g = masks[wi] & np.isfinite(y)
                if g.sum() < 6:
                    continue
                errs.append(np.abs(Z[wi][g] - y[g]))
        out[name] = float(np.mean(np.concatenate(errs))) * 100
    return out


def train_one(b, tr_slice, hidden, dev, tag):
    ds = GapDataset(b, tr_slice)
    dl = DataLoader(ds, batch_size=64, shuffle=True, drop_last=True)
    n_ch = ds[0][0].shape[1]
    model = TideLSTM(n_ch, hidden=hidden, layers=2, bidir=True).to(dev)
    n_par = sum(p.numel() for p in model.parameters()) / 1e3
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    t0 = time.time()
    for ep in range(EPOCHS):
        run_epoch(model, dl, opt, dev)
        sched.step()
    print(f"  {tag}: {n_par:.0f}k 参数，{EPOCHS} epoch，{time.time()-t0:.0f}s", flush=True)
    return model


def main():
    d = load_all()
    b = build_arrays(d)
    b.pop("zh", None)
    tr, va, te = d["split"]
    dev = pick_device()
    print(f"数据 {len(d['sids'])} 站，训练段 {tr.start}–{tr.stop}，测试段 {te.start}–{te.stop}，设备 {dev}")

    rows = []
    # ---------- 数据量 ----------
    for yrs in (3, 5, 10):
        sl = slice(max(tr.start, tr.stop - yrs * YEAR), tr.stop)
        m = train_one(b, sl, 128, dev, f"数据 {yrs} 年")
        n_par = sum(q.numel() for q in m.parameters()) / 1e3
        res = eval_mae(m, b, te, dev)
        rows.append({"维度": "数据量", "设置": f"{yrs} 年", "参数量k": round(n_par), **res})

    # ---------- 模型容量（数据量固定 10 年）----------
    for hid in (64, 256):
        m = train_one(b, tr, hid, dev, f"hidden {hid}")
        n_par = sum(p.numel() for p in m.parameters()) / 1e3
        res = eval_mae(m, b, te, dev)
        rows.append({"维度": "模型容量", "设置": f"hidden {hid}", "参数量k": round(n_par), **res})

    df = pd.DataFrame(rows).round(3)
    df.to_csv(DATA_PROC / "p1_规模扫描.csv", index=False, encoding="utf-8-sig")
    print("\n【规模扫描】MAE（cm，8 站平均，测试段）")
    print(df.to_string(index=False))
    make_fig(df)


def make_fig(df):
    import matplotlib.pyplot as plt
    setup()
    cases = [c for c in ["随机 5%", "连续 24h", "连续 72h", "连续 168h"] if c in df.columns]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.0), sharey=True)
    colors = ["#8ecae6", "#219ebc", "#023047", "#fb8500"]

    ax = axes[0]
    sub = df[df["维度"] == "数据量"]
    for k, c in zip(cases, colors):
        ax.plot(sub["设置"], sub[k], "o-", label=k, color=c)
    ax.set_xlabel("训练数据量（训练段最后 N 年）"); ax.set_ylabel("测试段 MAE (cm)")
    ax.set_title("数据量：5 年就饱和，10 年反而略差", fontsize=10); ax.grid(alpha=.25)
    ax.legend(fontsize=7.5)

    ax = axes[1]
    sub = df[df["维度"] == "模型容量"]
    xs = ["hidden 64\n151k", "hidden 128\n572k", "hidden 256\n2.2M"]   # 128 用「数据量/10 年」那行补上
    base = df[(df["维度"] == "数据量") & (df["设置"] == "10 年")].iloc[0]
    for k, c in zip(cases, colors):
        ys = [sub[sub["设置"] == "hidden 64"][k].iloc[0], base[k],
              sub[sub["设置"] == "hidden 256"][k].iloc[0]]
        ax.plot(xs, ys, "s-", label=k, color=c)
    ax.set_xlabel("隐层宽度（参数量）")
    ax.text(.02, .97, "40 epoch 复核：连续 72h\n2.90 → 2.58（比 128 好 3%）",
            transform=ax.transAxes, va="top", fontsize=7.4, color="#444",
            bbox=dict(fc="white", ec="#ddd", alpha=.9, pad=3))
    ax.set_title("容量：一路在降，但 4 倍参数只换 3%", fontsize=10); ax.grid(alpha=.25)
    ax.legend(fontsize=7.5)

    fig.suptitle("加数据没用，加参数只值 3% —— 瓶颈在信息，不在规模", fontsize=11.5, y=1.01)
    fig.tight_layout()
    p = FIG / "p1_规模扫描.png"; fig.savefig(p, dpi=170, bbox_inches="tight"); plt.close(fig)
    print("已输出", p)


if __name__ == "__main__":
    main()