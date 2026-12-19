#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""46_plot_routeB_cross_eps.py — 路线 B 跨 ε（ε=0.1 → 0.05）泛化汇总 → docs/fig_routeB_cross_eps.png

2×2:
(a) ε=0.05 的 25 个测试断面（5 折 × 5）：粗网格基线 / 零样本 e10 模型 / e05 从头 1200 步 / e10→e05 微调 300 步 / 混合 ε 训练 的 relL2 均值
(b) 逐断面散点：横轴粗网格基线 relL2，纵轴混合 ε 模型 relL2（对角线上=变好）
(c) fold0 训练曲线（relL2_test）：e10 1200 步 / e05 1200 步 / e05 3000 步
(d) 25 断面 × 5 方案 relL2 热图
"""
import glob
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

# matplotlib 自带字体（DejaVu / cm*）不在本机 fontlist 缓存里：对数轴刻度用 mathtext 需要它们，手动注册
_ttf = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
for _f in glob.glob(os.path.join(_ttf, "*.ttf")):
    try:
        fm.fontManager.addfont(_f)
    except Exception:
        pass

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Hiragino Sans GB", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
DOCS = os.path.join(HERE, "docs")


def gather_e05():
    """汇总 ε=0.05 的 25 断面逐断面 relL2。"""
    z = np.load(os.path.join(RES, "eval_cross_e10_to_e05.npz"))
    base = z["rel_base"]; zs = z["rel_pred"]
    scr = np.zeros(25); ft = np.zeros(25); mix = np.zeros(25); mix_base = np.zeros(25)
    for f in range(5):
        zz = np.load(os.path.join(RES, f"pino_data_e05_f{f}_s1200_w12.npz"))
        scr[zz["test_idx"]] = zz["rel_pred"]
        zz = np.load(os.path.join(RES, f"pino_ft_e05_f{f}_s300_w12.npz"))
        ft[zz["test_idx"]] = zz["rel_pred"]
        zz = np.load(os.path.join(RES, f"pino_data_mix_f{f}_s1200_w12.npz"))
        ti = zz["test_idx"]; od = ti % 2 == 1
        mix[(ti[od] - 1) // 2] = zz["rel_pred"][od]
        mix_base[(ti[od] - 1) // 2] = zz["rel_base"][od]
    assert np.allclose(base, mix_base)
    return base, zs, scr, ft, mix


def main():
    d = np.load(os.path.join(RES, "b_dataset_e05.npz"))
    secs = [str(s) for s in d["secs"]]
    base, zs, scr, ft, mix = gather_e05()

    fig, axs = plt.subplots(2, 2, figsize=(15, 11), gridspec_kw=dict(hspace=0.30, wspace=0.22))

    # (a) bars
    ax = axs[0, 0]
    labels = ["粗网格基线\n(插值)", "零样本\n(e10 模型→e05)", "e05 从头\n1200 步", "e10→e05 微调\n300 步", "混合 ε 训练\n50 断面 1200 步"]
    vals = [base.mean(), zs.mean(), scr.mean(), ft.mean(), mix.mean()]
    meds = [np.median(v) for v in (base, zs, scr, ft, mix)]
    imp = [np.nan, (zs < base).sum(), (scr < base).sum(), (ft < base).sum(), (mix < base).sum()]
    cols = ["0.6", "#1f77b4", "#ff7f0e", "#9467bd", "#2ca02c"]
    x = np.arange(len(vals))
    ax.bar(x, vals, color=cols, alpha=0.9, width=0.65)
    for i, v in enumerate(vals):
        s = f"{v:.4f}"
        if not np.isnan(imp[i]) and i > 0:
            s += f"\n{int(imp[i])}/25 改善"
        ax.text(i, v + 0.002, s, ha="center", va="bottom", fontsize=8,
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.0))
    ax.axhline(base.mean(), color="k", ls=":", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 0.15)
    ax.set_ylabel("ε=0.05 的 25 断面 relL2 均值")
    ax.set_title("(a) 跨 ε 泛化（ε=0.1 → 0.05，5 折交叉验证）")
    ax.grid(alpha=0.3, axis="y")

    # (b) scatter base vs mixed
    ax = axs[0, 1]
    good = mix < base
    ax.scatter(base[good], mix[good], s=42, color="#2ca02c", label=f"改善 {(mix < base).sum()}/25")
    ax.scatter(base[~good], mix[~good], s=42, color="#d62728", label=f"未改善 {(mix >= base).sum()}/25")
    mx = max(base.max(), mix.max()) * 1.05
    ax.plot([0, mx], [0, mx], "k--", lw=1, alpha=0.6)
    for i in range(25):
        if (not good[i]) or base[i] > 0.16 or mix[i] > 0.15:
            ax.annotate(secs[i], (base[i], mix[i]), textcoords="offset points", xytext=(4, 3), fontsize=7)
    ax.set_xlabel("粗网格插值 relL2"); ax.set_ylabel("混合 ε 模型 relL2")
    ax.set_title("(b) 逐断面：混合 ε 模型 vs 粗网格基线")
    ax.set_xlim(0, mx); ax.set_ylim(0, mx)
    ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower right")

    # (c) fold0 training curves
    ax = axs[1, 0]
    for fn, lab, c in [
        ("pino_data_f0_s1200_w12.npz", "e10 从头 1200 步（fold0）", "#1f77b4"),
        ("pino_data_e05_f0_s1200_w12.npz", "e05 从头 1200 步（fold0）", "#ff7f0e"),
        ("pino_data_e05_f0_s3000_w12.npz", "e05 从头 3000 步（fold0）", "#d62728"),
    ]:
        h = np.load(os.path.join(RES, fn))["hist"]
        ax.plot(h[:, 0], h[:, 2], color=c, lw=1.8, label=f"{lab} → {h[-1, 2]:.4f}")
    ax.set_xlabel("step"); ax.set_ylabel("测试 5 断面 relL2 均值")
    ax.set_title("(c) fold0 训练曲线：e05 加步数也压不下去")
    ax.set_yscale("log")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)

    # (d) heatmap 25 × 5
    ax = axs[1, 1]
    M = np.stack([base, zs, scr, ft, mix], axis=1)
    im = ax.imshow(M, aspect="auto", cmap="RdYlGn_r", vmin=0.0, vmax=0.30)
    ax.set_xticks(range(5)); ax.set_xticklabels(["基线", "零样本", "e05从头", "微调300", "混合ε"], fontsize=8)
    ax.set_yticks(range(25)); ax.set_yticklabels(secs, fontsize=6.5)
    for i in range(25):
        for j in range(5):
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=6,
                    color="k" if M[i, j] < 0.22 else "w")
    fig.colorbar(im, ax=ax, pad=0.02, label="relL2")
    ax.set_title("(d) 25 断面 × 5 方案 relL2")

    out = os.path.join(DOCS, "fig_routeB_cross_eps.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("saved", out)
    print("means:", np.round([v.mean() for v in (base, zs, scr, ft, mix)], 4))


if __name__ == "__main__":
    main()