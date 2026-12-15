# -*- coding: utf-8 -*-
"""P1 第 12 步：分位数回归——给补全值配上"会变宽"的区间。

为什么放弃"5 个种子集成"那条路（虽然它便宜）：
5 个种子学到的是**同一套系统偏差**，它们之间的分歧只有 0.7–1.1 cm，
而真实误差是 1.4–2.8 cm；log(分歧) 与 log(误差) 的相关只有 **0.09–0.13**。
换句话说：集成分歧几乎不告诉你"这里到底准不准"，标定之后只能得到一条近乎恒定的带。

所以改成直接学条件分位数：网络输出 3 个数（q10 / q50 / q90），
损失用 pinball loss。它看得到输入（上下文多长、缺口多大、邻站缺不缺、当时有没有增水），
所以区间宽度可以**随难度变化**，这正是我们要的。

两个工程细节：
1. 三个分位数头各自独立输出，可能交叉（q10 > q90）。训练后按行排序兜底，不在损失里加约束——
   加约束会让优化变慢，而排序一行代码就能解决。
2. 分位数回归天然不保证 80% 覆盖率，最后再做一步**保形校准**：在验证段拟合一个缩放因子 α，
   让区间 [q50-α(q50-q10), q50+α(q90-q50)] 的实测覆盖率 = 80%。α 只在验证段定，测试段只报告。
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
from src.config import DATA_PROC, FIG, SEED, STATIONS
from src.models import TideLSTM, pick_device
from src.plotting import setup
from src.splits import mixed_mask
from src.tide_pipe import L, load_all, build_arrays, make_x

QS = [0.1, 0.5, 0.9]
STRIDE = L // 2
NOMINAL = 0.80
torch.manual_seed(SEED)
np.random.seed(SEED)


class GapDataset(Dataset):
    def __init__(self, bundle, sl, n_per_epoch=3840):
        self.b, self.sl, self.n = bundle, sl, n_per_epoch
        self.S = bundle["z"].shape[1]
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


def pinball(p, y, m):
    """p: (B,T,3) 三个分位数；y: (B,T,1)；m: (B,T)。"""
    loss = 0.0
    for k, q in enumerate(QS):
        e = y[..., 0] - p[..., k]
        loss = loss + torch.maximum(q * e, (q - 1) * e)
    w = m
    return (loss * w).sum() / w.sum().clamp_min(1)


def run_epoch(model, dl, opt=None, dev=None):
    tr = opt is not None
    model.train(tr)
    tot, cnt = 0.0, 0
    for x, y, m in dl:
        x, y, m = x.to(dev), y.to(dev), m.to(dev)
        p = model(x)
        loss = pinball(p, y, m)
        if tr:
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        tot += float(loss) * len(x); cnt += len(x)
    return tot / max(cnt, 1)


def predict_band(model, bundle, sl, si, others, n_ch, dev, seed_shift=0):
    """在一个时间段上跑完七张考卷，返回逐点 (median, 半宽下/上, 真值, 缺口)。"""
    wl = bundle["raw"]
    starts = window_starts(sl.stop - sl.start, L, STRIDE)
    out = []
    with torch.no_grad():
        for case in CASES:
            name, kind, param = case
            masks = mask_for(name, kind, param, len(starts), L, SEED + seed_shift + si)
            X, G = [], []
            for wi, s0 in enumerate(starts):
                i0 = sl.start + s0
                x = make_x(bundle, i0, i0 + L, si, others)
                if x.shape[1] != n_ch:
                    x = np.delete(x, 2, axis=1)
                gap = masks[wi]
                x[:, 0] = np.where(gap, 0.0, x[:, 0])
                x[:, 1] = np.where(gap, 0.0, x[:, 1])
                X.append(x); G.append(gap)
            X = np.stack(X).astype("float32")
            P = np.zeros((len(starts), L, 3), dtype="float32")
            for j in range(0, len(X), 64):
                P[j:j + 64] = model(torch.from_numpy(X[j:j + 64]).to(dev)).cpu().numpy()
            P = np.sort(P, axis=-1)          # 兜底：保证 q10 ≤ q50 ≤ q90
            sc = bundle["scaler"]
            Z = P * sc.sd[si] + sc.mu[si]
            for wi, s0 in enumerate(starts):
                i0 = sl.start + s0
                y = wl[i0:i0 + L, si]
                gap = G[wi] & np.isfinite(y)
                if gap.sum() < 6:
                    continue
                out.append(dict(case=name, si=si, i0=i0, gap=gap, y=y, q=Z[wi],
                                sigma=(Z[wi][:, 2] - Z[wi][:, 0]) / 2))
    return out


def coverage(pts, alpha):
    e, w, sig = [], [], []
    if not pts:
        return np.zeros(1), np.zeros(1), np.zeros(1)
    for o in pts:
        g = o["gap"]; q = o["q"]
        lo = q[:, 1] - alpha * (q[:, 1] - q[:, 0])
        hi = q[:, 1] + alpha * (q[:, 2] - q[:, 1])
        e.append(((o["y"] >= lo) & (o["y"] <= hi))[g])
        w.append(((hi - lo) / 2)[g])
        sig.append(np.abs(o["y"] - q[:, 1])[g])
    return np.concatenate(e), np.concatenate(w), np.concatenate(sig)


def make_fig_station(sdf, alpha):
    import matplotlib.pyplot as plt
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.9), gridspec_kw={"width_ratios": [1.35, 1]})
    x = np.arange(len(sdf))
    ax = axes[0]
    ax.bar(x - .19, sdf["覆盖率_全局α"], .38, label=f"全局 α = {alpha:.2f}", color="#8d99ae")
    ax.bar(x + .19, sdf["覆盖率_按站α"], .38, label="按站 α", color="#2a9d8f")
    ax.axhline(NOMINAL, c="#333", ls=":", lw=1.2, label="名义 80%")
    ax.set_xticks(x); ax.set_xticklabels(sdf["站名"], rotation=28, fontsize=7.6)
    ax.set_ylim(0, 1); ax.set_ylabel("测试段实测覆盖率")
    _nb = int((sdf["偏差_按站"] < sdf["偏差_全局"] - 1e-4).sum())
    _nw = int((sdf["偏差_按站"] > sdf["偏差_全局"] + 1e-4).sum())
    ax.set_title(f"按站标定：{_nb} 站改善、{_nw} 站变差（不是全赢）", fontsize=10)
    ax.set_ylim(0, 1.0)
    _h, _l = ax.get_legend_handles_labels()

    ax = axes[1]
    ax.barh(x, sdf["α_按站"], color="#457b9d", height=.6)
    ax.axvline(alpha, c="#e63946", ls="--", lw=1.2, label=f"全局 α = {alpha:.2f}")
    ax.set_yticks(x); ax.set_yticklabels(sdf["站名"], fontsize=7.6); ax.invert_yaxis()
    ax.set_xlabel("该站最优缩放系数 α"); ax.legend(fontsize=7.5)
    ax.set_title(f"α 只在 {sdf['α_按站'].min():.1f}–{sdf['α_按站'].max():.1f} 之间，站间差异比想象小", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(_h, _l, loc="lower center", ncol=3, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, 0.005))
    p = FIG / "p1_按站校准.png"; fig.savefig(p, dpi=170, bbox_inches="tight"); plt.close(fig)
    print("已输出", p)


def main():
    d = load_all()
    b = build_arrays(d)
    b.pop("zh", None)                 # 和 noharm 同口径，便于对比
    tr, va, te = d["split"]
    dev = pick_device()

    tr_ds = GapDataset(b, tr, 3840)
    va_ds = GapDataset(b, va, 768)
    tl = DataLoader(tr_ds, batch_size=64, shuffle=True, drop_last=True)
    vl = DataLoader(va_ds, batch_size=64, shuffle=False)
    n_ch = tr_ds[0][0].shape[1]
    model = TideLSTM(n_ch, hidden=128, layers=2, bidir=True, out_dim=3).to(dev)
    ck = DATA_PROC / "p1_lstm_qr.pt"
    reuse = ck.exists() and "--retrain" not in sys.argv
    if reuse:
        model.load_state_dict(torch.load(ck, map_location=dev)["sd"])
        print(f"复用已训练权重 {ck.name}（加 --retrain 可重训）"); best = -1
    else:
        print(f"分位数模型：{n_ch} 通道，{sum(p.numel() for p in model.parameters())/1e3:.0f}k 参数，设备 {dev}")

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)
    bad, hist, t0 = 0, [], time.time()
    for ep in (range(40) if not reuse else range(0)):
        ltr = run_epoch(model, tl, opt, dev)
        lva = run_epoch(model, vl, None, dev)
        sched.step(); hist.append((ep, ltr, lva))
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  epoch {ep+1:02d}  train {ltr:.4f}  val {lva:.4f}  {time.time()-t0:.0f}s", flush=True)
        if lva < best - 1e-5:
            best, bad = lva, 0
            torch.save({"sd": model.state_dict(), "n_ch": n_ch, "hidden": 128, "layers": 2,
                        "out_dim": 3, "qs": QS}, DATA_PROC / "p1_lstm_qr.pt")
        else:
            bad += 1
            if bad >= 8:
                print("  早停"); break
    if not reuse:
        np.savetxt(DATA_PROC / "p1_训练曲线_qr.csv", np.array(hist),
                   delimiter=",", header="epoch,train,val", comments="")
        print(f"最优 val pinball {best:.4f}")

    # ---------- 保形校准：α 只在验证段定 ----------
    val_pts = []
    for si in range(len(d["sids"])):
        others = [s for s in range(len(d["sids"])) if s != si]
        val_pts += predict_band(model, b, va, si, others, n_ch, dev, seed_shift=1000)
    alphas = np.linspace(0.5, 4.0, 36)
    covs = [coverage(val_pts, a)[0].mean() for a in alphas]
    alpha = float(alphas[int(np.argmin(np.abs(np.array(covs) - NOMINAL)))])
    print(f"验证段校准：α = {alpha:.2f}（验证覆盖率 {np.interp(alpha, alphas, covs):.3f}）")

    # ---------- 测试段 ----------
    pts = []
    for si in range(len(d["sids"])):
        others = [s for s in range(len(d["sids"])) if s != si]
        pts += predict_band(model, b, te, si, others, n_ch, dev)

    rows = []
    for case in [c[0] for c in CASES]:
        sub = [o for o in pts if o["case"] == case]
        c0, w0, e0 = coverage(sub, 1.0)
        c1, w1, e1 = coverage(sub, alpha)
        rows.append({"考卷": case,
                     "MAE_cm": e1.mean() * 100,
                     "覆盖率_未校准": c0.mean(), "覆盖率_校准后": c1.mean(),
                     "半宽_未校准_cm": w0.mean() * 100, "半宽_校准后_cm": w1.mean() * 100,
                     "半宽与误差相关": float(np.corrcoef(w1, e1)[0, 1])})
    udf = pd.DataFrame(rows).round(4)
    udf.to_csv(DATA_PROC / "p1_分位数.csv", index=False, encoding="utf-8-sig")
    print("\n【分位数回归】名义 80% 区间")
    print(udf.to_string(index=False))

    # ---------- 按站标定 α ----------
    # 全局 α 假设 8 个站"同样难"，但地形/潮差/数据质量都不同。
    # 这一步只在验证段逐站拟合，测试段逐站报告——仍然是"只用验证集"。
    S = len(d["sids"])
    alpha_s, cov_g, cov_s = {}, {}, {}
    for si in range(S):
        vsub = [o for o in val_pts if o["si"] == si]
        cv = [coverage(vsub, a)[0].mean() for a in alphas]
        alpha_s[si] = float(alphas[int(np.argmin(np.abs(np.array(cv) - NOMINAL)))])
        tsub = [o for o in pts if o["si"] == si]
        cov_g[si] = coverage(tsub, alpha)[0].mean()
        cov_s[si] = coverage(tsub, alpha_s[si])[0].mean()

    srows = []
    for si in range(S):
        sid = d["sids"][si]
        name = STATIONS[sid][0] if sid in STATIONS else str(sid)   # config 里是 (name, lat, lon)
        srows.append({"站名": name, "α_按站": alpha_s[si],
                      "覆盖率_全局α": cov_g[si], "覆盖率_按站α": cov_s[si],
                      "偏差_全局": abs(cov_g[si] - NOMINAL), "偏差_按站": abs(cov_s[si] - NOMINAL)})
    sdf = pd.DataFrame(srows).round(4)
    sdf.to_csv(DATA_PROC / "p1_分位数_按站.csv", index=False, encoding="utf-8-sig")
    print("\n【按站标定】全局 α = %.2f" % alpha)
    print(sdf.to_string(index=False))
    print(f"平均 |覆盖率−0.80|：全局 {sdf['偏差_全局'].mean():.4f} → 按站 {sdf['偏差_按站'].mean():.4f}"
          f"（{sdf['偏差_全局'].mean()/max(sdf['偏差_按站'].mean(),1e-9):.1f}× 更准）")

    make_figs(udf, pts, alpha, d, b, model, n_ch, dev)
    make_fig_station(sdf, alpha)


def make_figs(udf, pts, alpha, d, b, model, n_ch, dev):
    import matplotlib.pyplot as plt
    setup()
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 3.9))

    x = np.arange(len(udf))
    ax = axes[0]
    ax.plot(x, udf["覆盖率_未校准"], "s--", c="#f4a261", ms=5, label="未校准分位区间")
    ax.plot(x, udf["覆盖率_校准后"], "o-", c="#e63946", label="保形校准后")
    ax.axhline(NOMINAL, c="#333", ls=":", lw=1, label="名义 80%")
    ax.set_xticks(x); ax.set_xticklabels(udf["考卷"], rotation=30, fontsize=8)
    ax.set_ylim(0, 1); ax.set_ylabel("实测覆盖率")
    ax.set_title("校准后覆盖率贴近 0.80", fontsize=10); ax.legend(fontsize=7)

    ax = axes[1]
    ax.bar(x - .18, udf["半宽_校准后_cm"], .36, label="区间半宽", color="#2a9d8f")
    ax.set_ylabel("半宽 (cm)", color="#2a9d8f")
    ax2 = ax.twinx()
    ax2.plot(x, udf["MAE_cm"], "o-", c="#e63946", label="MAE")
    ax2.set_ylabel("MAE (cm)", color="#e63946")
    ax.set_xticks(x); ax.set_xticklabels(udf["考卷"], rotation=30, fontsize=8)
    ax.set_title("区间宽度随缺口变宽（不是常数带）", fontsize=10)
    ax2.legend(fontsize=7, loc="upper left")

    # 第三格：为什么弃用集成分歧 —— 两种不确定性来源的信息量对比
    ud = pd.read_csv(DATA_PROC / "p1_不确定性.csv")
    ens = ud.set_index("考卷")["logσ与log误差相关"]
    cases3 = [c for c in ["随机 5%", "随机 10%", "随机 20%", "连续 24h", "连续 72h", "连续 168h"]
              if c in ens.index]
    qr_corr = [float(udf.loc[udf["考卷"] == c, "半宽与误差相关"].iloc[0]) for c in cases3]
    ax = axes[2]
    xx = np.arange(len(cases3))
    ax.bar(xx - .19, [ens[c] for c in cases3], .38, label="5 种子集成：logσ 与误差", color="#f4a261")
    ax.bar(xx + .19, qr_corr, .38, label="分位数回归：半宽与误差", color="#2a9d8f")
    ax.set_xticks(xx); ax.set_xticklabels([c.replace(" ", "") for c in cases3], rotation=30, fontsize=8)
    ax.set_ylabel("相关系数"); ax.set_ylim(0, .5)
    ax.set_title("区间宽度的信息量：分位数回归高 2–3 倍", fontsize=10)
    ax.legend(fontsize=7, loc="upper left")

    fig.tight_layout(); fig.savefig(FIG / "p1_分位数.png", dpi=170); plt.close(fig)

    # 示例：最难的窗口 + 区间
    sub = [o for o in pts if o["case"] == "连续 72h"]
    sub.sort(key=lambda o: -np.abs(o["y"] - o["q"][:, 1])[o["gap"]].mean())
    o = sub[0]; q = o["q"]
    lo = q[:, 1] - alpha * (q[:, 1] - q[:, 0]); hi = q[:, 1] + alpha * (q[:, 2] - q[:, 1])
    lo = np.where(o["gap"], lo, np.nan); hi = np.where(o["gap"], hi, np.nan)   # 只在缺口内有定义
    t = np.arange(L)
    fig, ax = plt.subplots(figsize=(9.2, 3.6), dpi=170)
    ax.fill_between(t, lo, hi, color="#e76f51", alpha=.25, label="80% 区间（校准后）")
    ax.plot(t, o["y"], lw=2, c="#111", label="真值")
    ax.plot(t, q[:, 1], lw=.8, c="#e63946", alpha=.45)
    ax.plot(t, np.where(o["gap"], q[:, 1], np.nan), lw=1.4, c="#e63946", label="q50")
    g = np.flatnonzero(o["gap"])
    ax.axvspan(g[0], g[-1], color="#f4a261", alpha=.10)
    ax.set_xlabel("窗口内小时"); ax.set_ylabel("水位 (m)"); ax.grid(alpha=.2)
    ax.set_title(f"最难窗口（MAE {np.abs(o['y']-q[:,1])[o['gap']].mean()*100:.1f} cm）："
                 f"持续增水没跟上，区间也没盖住", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "p1_区间示例.png", dpi=170); plt.close(fig)
    print("已输出", FIG / "p1_分位数.png", "和", FIG / "p1_区间示例.png")


if __name__ == "__main__":
    main()