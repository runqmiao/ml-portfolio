# -*- coding: utf-8 -*-
"""P1 第 28 步：大尺度信号如果进不了神经网络，能不能改进物理基线？（3.19）

26 号的结果很难看但很有信息量：把 Kwajalein/Wake 的亚潮余水位直接当外生通道喂给 LSTM，
误差反而涨 7–20%，关岛最惨（+51%）。把通道在推理时置零，误差立刻回落
（Apra 5.77 → 4.77）——说明**模型在洞里直接抄那条平滑曲线**，而这条曲线来自 2600 km 外，
相位和振幅都对不上，抄得越用力越糟。

所以换个位置用它：不去教网络，而是**改进基线本身**。
思路是把"回归能解释的部分"从残差里先扣掉，再对剩下的做插值：

    r = a·basin + b + r'          （a,b 用训练段最小二乘）
    缺口内：r̂ = a·basin(洞内) + b + 线性插值(r' 的两端)

basin 在洞里是**可观测的外生量**，r' 才是只能靠连续性推的部分。
如果这一步能把"调和+残差插值"的 168 h 误差压下去，就证明大尺度信号确实有信息量，
只是神经网络还没学会怎么用——这个区分对项目很重要：**信息问题**和**模型问题**不能混着说。

产出：p1_大尺度基线.csv、figures/p1_大尺度基线.png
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
from src.basin import build as build_basin
from src.cases import CASES, mask_for, window_starts
from src.config import DATA_PROC, FIG, SEED, STATIONS
from src.plotting import setup
from src.tide_pipe import L, load_all

STRIDE = L // 2
WIN = 39
CASES4 = [c for c in CASES if c[0] in ("随机 5%", "连续 24h", "连续 72h", "连续 168h")]


def lowpass(a, w=WIN):
    v = np.isfinite(a).astype("float64")
    x = np.where(np.isfinite(a), a, 0.0)
    num = np.convolve(x, np.ones(w), mode="same")
    den = np.convolve(v, np.ones(w), mode="same")
    out = np.where(den > w * 0.5, num / np.maximum(den, 1), np.nan)
    out[:w] = np.nan
    out[-w:] = np.nan
    return out


def _m03():
    import importlib.util
    spec = importlib.util.spec_from_file_location("m03", ROOT / "p1_潮位补全" / "03_基线.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def interp_resid(r, gap):
    """缺口内对残差做线性插值：只用洞两端最近的有效观测（与 03 号基线同口径）。"""
    out = r.copy()
    idx = np.arange(len(r))
    ok = np.isfinite(r) & ~gap
    if ok.sum() < 2:
        return out
    out[gap] = np.interp(idx[gap], idx[ok], r[ok])
    return out


def main():
    m03 = _m03()
    d = load_all()
    sids, wl, obs = d["sids"], d["wl"], d["obs"]
    tr, va, te = d["split"]

    basin, names = build_basin(len(wl))
    Xb = np.column_stack([lowpass(basin[:, 0]), lowpass(basin[:, 1]), basin[:, 2]])
    Xb = np.where(np.isfinite(Xb), Xb, 0.0)

    starts = [te.start + s for s in window_starts(te.stop - te.start, L, STRIDE)]
    rows = []
    for si, sid in enumerate(sids):
        # 回归系数：只用训练段（残差相对"长历史调和"算，和 03 的标定口径一致）
        from src import baselines as B
        t_tr = np.arange(len(wl), dtype="float64")
        m_tr = obs[:, si] & np.isfinite(wl[:, si])
        m_tr[tr.stop:] = False
        co = B.harmonic_coef(t_tr, wl[:, si], m_tr)
        h_tr = B.harmonic_apply(co, t_tr)
        r_tr = np.where(m_tr, wl[:, si] - h_tr, np.nan)
        mm = np.isfinite(r_tr)
        A = np.column_stack([np.ones(mm.sum()), Xb[mm]])
        beta, *_ = np.linalg.lstsq(A, r_tr[mm], rcond=None)

        for cname, kind, param in CASES4:
            masks = mask_for(cname, kind, param, len(starts), L, SEED + si)
            hw = m03.harmonic_pred(wl, obs, te, [s - te.start for s in starts], si, masks)
            e_old, e_new = [], []
            for wi in range(len(starts)):
                s0 = starts[wi]
                gap = masks[wi]
                y = wl[s0:s0 + L, si].astype("float64")
                ok_obs = np.isfinite(y) & ~gap
                truth = y[gap]
                if truth.size == 0 or ok_obs.sum() < 24:
                    continue
                h = hw[wi]
                r = np.where(ok_obs, y - h, np.nan)
                # 旧基线：残差插值
                pred_old = h + interp_resid(r, gap)
                # 新基线：扣掉大尺度解释项、插完再加回
                expl = np.column_stack([np.ones(L), Xb[s0:s0 + L]]) @ beta
                rp = np.where(ok_obs, y - h - expl, np.nan)
                pred_new = h + interp_resid(rp, gap) + expl
                good = np.isfinite(truth)
                e_old.append(np.abs(pred_old[gap][good] - truth[good]))
                e_new.append(np.abs(pred_new[gap][good] - truth[good]))
            rows.append({"站": STATIONS[sid][0], "考卷": cname,
                         "调和+残差插值": float(np.mean(np.concatenate(e_old))) * 100,
                         "调和+大尺度回归+残差插值": float(np.mean(np.concatenate(e_new))) * 100})
        print(f"  {STATIONS[sid][0]} 完成", flush=True)

    df = pd.DataFrame(rows)
    df["变化%"] = (df["调和+大尺度回归+残差插值"] / df["调和+残差插值"] - 1) * 100
    df.round(3).to_csv(DATA_PROC / "p1_大尺度基线.csv", index=False, encoding="utf-8-sig")

    piv = df.groupby("考卷")[["调和+残差插值", "调和+大尺度回归+残差插值"]].mean()
    piv = piv.reindex([c[0] for c in CASES4])
    print("\n8 站平均 MAE (cm)")
    print((piv.assign(变化=piv.iloc[:, 1] / piv.iloc[:, 0] * 100 - 100)).round(2).to_string())

    setup()
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.1), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    x = np.arange(len(piv))
    ax.bar(x - .19, piv.iloc[:, 0], .38, color="#8d99ae", label="调和 + 残差插值（原基线）")
    ax.bar(x + .19, piv.iloc[:, 1], .38, color="#2a9d8f", label="+ 大尺度回归（先扣后加）")
    for i, (a_, b_) in enumerate(zip(piv.iloc[:, 0], piv.iloc[:, 1])):
        ax.annotate(f"{(b_/a_-1)*100:+.1f}%", (i + .19, max(a_, b_) + .05), ha="center",
                    fontsize=7, color="#2a9d8f" if b_ < a_ else "#b56576")
    ax.set_xticks(x); ax.set_xticklabels(piv.index, fontsize=8)
    ax.set_ylabel("MAE (cm)"); ax.grid(alpha=.22, axis="y"); ax.legend(fontsize=8)
    ax.set_title("放进基线：除 168 h 的 −0.3%，其余考卷都落在 0.0%", fontsize=10)

    ax = axes[1]
    for k, case in enumerate(["连续 72h", "连续 168h"]):
        sub = df[df["考卷"] == case].set_index("站")["变化%"]
        sub = sub.reindex([STATIONS[s][0] for s in sids])
        ax.barh(np.arange(len(sub)) + (k - .5) * .38, sub, .38,
                label=case, color=["#457b9d", "#e07a5f"][k])
    ax.axvline(0, c="k", lw=.9); ax.axvline(-2, ls="--", lw=.9, c="#e63946")
    ax.text(-1.7, -.7, "判据 -2%", fontsize=7, color="#e63946", ha="right")
    ax.set_yticks(np.arange(len(sids)))
    ax.set_yticklabels([STATIONS[s][0] for s in sids], fontsize=7.5)
    ax.invert_yaxis(); ax.set_xlabel("相对原基线的 MAE 变化 (%)")
    ax.grid(alpha=.22, axis="x"); ax.legend(fontsize=7.5)
    ax.set_title("逐站：只有 Apra 的 168 h 洞真实受益（−1.7%）", fontsize=10)
    fig.tight_layout()
    p = FIG / "p1_大尺度基线.png"; fig.savefig(p, dpi=170); plt.close(fig)
    print("已输出", p)


if __name__ == "__main__":
    main()