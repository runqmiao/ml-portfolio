# -*- coding: utf-8 -*-
"""P1 第 29 步：大尺度信号在"长洞"里才有用吗？（3.19 补充）

28 号证明：在 24–168 h 的洞里，大尺度回归对基线只有 −0.35% 的贡献，等于没有。
原因不难理解——7 天以内的余水位本身是平滑的，边插值已经把慢变部分带过去了，
大尺度信号解释的那部分方差**和连续性重复**。

那它到底什么时候不重复？**当洞长到连续性失效的时候。**
所以这一步用 30 天的合成长洞做敏感性检验：这个尺度上，边插值已经抓不住慢变，
ENSO 尺度的大尺度信号才可能变成唯一的信息来源。

产出：p1_长洞大尺度.csv、figures/p1_长洞大尺度.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import baselines as B
from src.basin import build as build_basin
from src.config import DATA_PROC, FIG, STATIONS
from src.plotting import setup
from src.tide_pipe import load_all

CTX = 180 * 24        # 调和标定用的前置长度（h）
LEAD = 10 * 24        # 洞两端各留 10 天上下文
HOLES = [24 * 7, 24 * 15, 24 * 30, 24 * 60]     # 7 / 15 / 30 / 60 天
STEP = 24 * 60        # 相邻洞的间隔


def lowpass(a, w=39):
    v = np.isfinite(a).astype("float64")
    x = np.where(np.isfinite(a), a, 0.0)
    num = np.convolve(x, np.ones(w), mode="same")
    den = np.convolve(v, np.ones(w), mode="same")
    out = np.where(den > w * 0.5, num / np.maximum(den, 1), np.nan)
    out[:w] = np.nan
    out[-w:] = np.nan
    return out


def main():
    d = load_all()
    sids, wl, obs = d["sids"], d["wl"], d["obs"]
    tr, va, te = d["split"]
    n = len(wl)
    basin, _ = build_basin(n)
    Xb = np.where(np.isfinite(basin), basin, 0.0)
    Xb = np.column_stack([lowpass(Xb[:, 0]), lowpass(Xb[:, 1]), Xb[:, 2]])
    Xb = np.where(np.isfinite(Xb), Xb, 0.0)

    rows = []
    for si, sid in enumerate(sids):
        # 大尺度回归系数（训练段）
        t = np.arange(n, dtype="float64")
        m_tr = obs[:, si] & np.isfinite(wl[:, si])
        m_tr[tr.stop:] = False
        co = B.harmonic_coef(t, wl[:, si], m_tr)
        r_tr = np.where(m_tr, wl[:, si] - B.harmonic_apply(co, t), np.nan)
        mm = np.isfinite(r_tr)
        beta, *_ = np.linalg.lstsq(np.column_stack([np.ones(mm.sum()), Xb[mm]]), r_tr[mm], rcond=None)

        for hl in HOLES:
            e_old, e_new = [], []
            gs = te.start + LEAD
            while gs + hl < te.stop - LEAD:
                c0 = max(0, gs - CTX)
                sl = slice(c0, gs + hl)
                y = wl[sl, si].astype("float64").copy()
                ok = obs[sl, si] & np.isfinite(y)
                ok[gs - c0:gs - c0 + hl] = False          # 洞里无观测（模拟真实缺测）
                tfit = np.arange(c0, gs + hl, dtype="float64")
                if ok.sum() < 24 * 30:
                    gs += STEP; continue
                h = B.harmonic_apply(B.harmonic_coef(tfit, y, ok), tfit)
                r = np.where(ok, y - h, np.nan)
                gi = np.arange(len(y))
                old = np.interp(gi, gi[ok], r[ok]) if ok.sum() > 1 else np.zeros_like(y)
                expl = np.column_stack([np.ones(len(y)), Xb[c0:gs + hl]]) @ beta
                rp = np.where(ok, y - h - expl, np.nan)
                new = (np.interp(gi, gi[ok], rp[ok]) if ok.sum() > 1 else np.zeros_like(y)) + expl
                truth = y[gs - c0:gs - c0 + hl]
                good = np.isfinite(truth)
                e_old.append(np.abs(h[gs - c0:gs - c0 + hl] + old[gs - c0:gs - c0 + hl] - truth)[good])
                e_new.append(np.abs(h[gs - c0:gs - c0 + hl] + new[gs - c0:gs - c0 + hl] - truth)[good])
                gs += STEP
            if not e_old:
                continue
            rows.append({"站": STATIONS[sid][0], "洞长天": hl // 24,
                         "插值": float(np.mean(np.concatenate(e_old))) * 100,
                         "插值+大尺度": float(np.mean(np.concatenate(e_new))) * 100})
        print(f"  {STATIONS[sid][0]} 完成", flush=True)

    df = pd.DataFrame(rows)
    df["变化%"] = (df["插值+大尺度"] / df["插值"] - 1) * 100
    df.round(3).to_csv(DATA_PROC / "p1_长洞大尺度.csv", index=False, encoding="utf-8-sig")
    piv = df.groupby("洞长天")[["插值", "插值+大尺度"]].mean()
    print("\n8 站平均 MAE (cm)")
    print(piv.assign(变化=piv.iloc[:, 1] / piv.iloc[:, 0] * 100 - 100).round(2).to_string())

    setup()
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.0), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    x = np.arange(len(piv))
    ax.plot(x, piv["插值"], "o-", c="#8d99ae", label="线性插值（只用连续性）")
    ax.plot(x, piv["插值+大尺度"], "s-", c="#2a9d8f", label="插值 + 大尺度回归")
    for i, (a_, b_) in enumerate(zip(piv["插值"], piv["插值+大尺度"])):
        ax.annotate(f"{(b_/a_-1)*100:+.1f}%", (i, max(a_, b_) + .15), ha="center", fontsize=7,
                    color="#2a9d8f" if b_ < a_ else "#b56576")
    ax.set_xticks(x); ax.set_xticklabels([f"{int(v)} 天" for v in piv.index])
    ax.set_xlabel("洞长"); ax.set_ylabel("MAE (cm)")
    ax.grid(alpha=.22); ax.legend(fontsize=8)
    ax.set_title("假设被证伪：7 天有小幅收益，30–60 天反而变差", fontsize=10)

    ax = axes[1]
    sub = df[df["洞长天"] == 30].set_index("站")["变化%"]
    sub = sub.reindex([STATIONS[s][0] for s in sids])
    ax.barh(np.arange(len(sub)), sub, color="#457b9d")
    ax.axvline(0, c="k", lw=.9); ax.axvline(-2, ls="--", lw=.9, c="#e63946")
    ax.set_yticks(np.arange(len(sub))); ax.set_yticklabels(sub.index, fontsize=7.5)
    ax.invert_yaxis(); ax.set_xlabel("30 天洞的 MAE 变化 (%)")
    ax.grid(alpha=.22, axis="x")
    ax.set_title("30 天洞：关岛两站反而最差（+9%）", fontsize=10)
    fig.tight_layout()
    p = FIG / "p1_长洞大尺度.png"; fig.savefig(p, dpi=170); plt.close(fig)
    print("已输出", p)


if __name__ == "__main__":
    main()