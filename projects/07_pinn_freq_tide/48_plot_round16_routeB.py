#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""48_plot_round16_routeB.py — 第 16 轮 路线 B 泛化补齐 → docs/fig_round16_routeB.png

2×2:
(a) 3×3 迁移矩阵（行=训练模型的 ε，列=测试数据的 ε）：格子写「pred/基线 比值（pred 均值）」，对角线=域内 1200 步
(b) ε=0.02 的五个方案（基线 / e10 零样本 / e05 零样本 / e02 从头 / 3ε 混合）
(c) 三档 ε 下 单ε域内 / 2ε混合 / 3ε混合 的 mean relL2（虚线=粗插值基线）
(d) 跨粗化倍数 m 的零样本迁移：m=3 与 m=4（基线 / m2 模型零样本 / 域内训练）
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Hiragino Sans GB", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
DOCS = os.path.join(HERE, "docs")


def mean_of(pattern):
    v = []
    for f in range(5):
        v.append(np.load(os.path.join(RES, pattern.format(f=f) + ".npz"))["rel_pred"])
    return float(np.concatenate(v).mean())


def main():
    # ---------- numbers ----------
    base = {
        "e10": float(np.load(os.path.join(RES, "eval_cross_e05_to_e10.npz"))["rel_base"].mean()),
        "e05": float(np.load(os.path.join(RES, "eval_cross_e10_to_e05.npz"))["rel_base"].mean()),
        "e02": float(np.load(os.path.join(RES, "eval_cross_e10_to_e02.npz"))["rel_base"].mean()),
    }
    inline = {
        "e10": mean_of("pino_data_f{f}_s1200_w12"),
        "e05": mean_of("pino_data_e05_f{f}_s1200_w12"),
        "e02": mean_of("pino_data_e02_f{f}_s1200_w12"),
    }
    zs = {  # (model, data) -> mean
        ("e10", "e05"): float(np.load(os.path.join(RES, "eval_cross_e10_to_e05.npz"))["rel_pred"].mean()),
        ("e10", "e02"): float(np.load(os.path.join(RES, "eval_cross_e10_to_e02.npz"))["rel_pred"].mean()),
        ("e05", "e10"): float(np.load(os.path.join(RES, "eval_cross_e05_to_e10.npz"))["rel_pred"].mean()),
        ("e05", "e02"): float(np.load(os.path.join(RES, "eval_cross_e05_to_e02.npz"))["rel_pred"].mean()),
        ("e02", "e10"): float(np.load(os.path.join(RES, "eval_cross_e02_to_e10.npz"))["rel_pred"].mean()),
        ("e02", "e05"): float(np.load(os.path.join(RES, "eval_cross_e02_to_e05.npz"))["rel_pred"].mean()),
    }
    ms = np.load(os.path.join(RES, "mix3_summary.npz"))
    mix3 = {"e10": float(ms["e10_pred"].mean()), "e05": float(ms["e05_pred"].mean()), "e02": float(ms["e02_pred"].mean())}
    mix2 = {"e10": 0.0521, "e05": 0.1025}
    # cross-m
    cm = {}
    for m in (3, 4):
        z = np.load(os.path.join(RES, f"eval_cross_m2_to_m{m}.npz"))
        ind = np.concatenate([np.load(os.path.join(RES, f"pino_data_m{m}_f{f}_s1200_w12.npz"))["rel_pred"] for f in range(5)])
        cm[m] = dict(base=float(z["rel_base"].mean()), zs=float(z["rel_pred"].mean()), ind=float(ind.mean()))

    print("inline", np.round(list(inline.values()), 4))
    print("zs", {k: round(v, 4) for k, v in zs.items()})
    print("mix3", mix3, "cm", cm)

    fig, axs = plt.subplots(2, 2, figsize=(15.5, 11), gridspec_kw=dict(hspace=0.30, wspace=0.22))
    tags = ["e10", "e05", "e02"]
    labs = ["ε=0.10", "ε=0.05", "ε=0.02"]

    # (a) 3×3 ratio matrix
    ax = axs[0, 0]
    M = np.zeros((3, 3)); V = np.zeros((3, 3))
    for i, mo in enumerate(tags):
        for j, da in enumerate(tags):
            val = inline[mo] if mo == da else zs[(mo, da)]
            M[i, j] = val / base[da]; V[i, j] = val
    norm = TwoSlopeNorm(vmin=0.6, vcenter=1.0, vmax=1.95)
    im = ax.imshow(M, cmap="RdYlGn_r", norm=norm, aspect="auto")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{M[i, j]:.2f}\n({V[i, j]:.3f})", ha="center", va="center", fontsize=9,
                    fontweight="bold" if i == j else "normal")
    for i in range(3):
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec="k", lw=2))
    ax.set_xticks(range(3)); ax.set_xticklabels(labs); ax.set_yticks(range(3))
    ax.set_yticklabels(["e10 模型\n(ε=0.1 训)", "e05 模型\n(ε=0.05 训)", "e02 模型\n(ε=0.02 训)"])
    ax.set_xlabel("测试数据"); ax.set_ylabel("训练模型")
    ax.set_title("(a) 跨 ε 零样本迁移矩阵：pred / 粗插值基线（括号内 pred 均值）\n绿 <1 变好，红 >1 变差；黑框=域内")
    fig.colorbar(im, ax=ax, pad=0.02, label="pred / 基线")

    # (b) e02 五方案
    ax = axs[0, 1]
    names = ["粗插值\n基线", "e10 零样本", "e05 零样本", "e02 从头\n1200 步", "3ε 混合\n1200 步"]
    vals = [base["e02"], zs[("e10", "e02")], zs[("e05", "e02")], inline["e02"], mix3["e02"]]
    cols = ["0.6", "#1f77b4", "#1f77b4", "#ff7f0e", "#2ca02c"]
    x = np.arange(5)
    ax.bar(x, vals, color=cols, alpha=0.9)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.002, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(base["e02"], color="k", ls=":", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8)
    ax.set_ylim(0.22, 0.29); ax.set_ylabel("ε=0.02 的 25 断面 mean relL2")
    ax.set_title("(b) ε=0.02：零样本与端到端从头都基本不动，3ε 混合降 8%")
    ax.grid(alpha=0.3, axis="y")

    # (c) grouping by ε
    ax = axs[1, 0]
    xs = np.arange(3); w = 0.27
    a1 = [inline[t] for t in tags]
    a2 = [mix2[t] if t in mix2 else np.nan for t in tags]
    a3 = [mix3[t] for t in tags]
    ax.bar(xs - w, a1, w, color="#1f77b4", label="单 ε 域内（1200 步）")
    ax.bar(xs, a2, w, color="#9467bd", label="2ε 混合（e10+e05，50 断面）")
    ax.bar(xs + w, a3, w, color="#2ca02c", label="3ε 混合（75 断面）")
    ax.plot(xs, [base[t] for t in tags], "k_", ms=22, mew=2, label="粗插值基线")
    for i, t in enumerate(tags):
        for dx, v in [(-w, a1[i]), (0, a2[i]), (w, a3[i])]:
            if np.isfinite(v):
                ax.text(xs[i] + dx, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
        ax.text(xs[i], base[t] + 0.006, f"base {base[t]:.3f}", ha="center", fontsize=7)
    ax.set_xticks(xs); ax.set_xticklabels(["ε=0.1", "ε=0.05", "ε=0.02"])
    ax.set_ylim(0, 0.32); ax.set_ylabel("25 断面 mean relL2")
    ax.set_title("(c) 各 ε 上：单 ε 域内 vs 2ε 混合 vs 3ε 混合")
    ax.legend(fontsize=7.5, loc="upper left"); ax.grid(alpha=0.3, axis="y")

    # (d) cross-m zero-shot
    ax = axs[1, 1]
    ms_ = [3, 4]; xs = np.arange(2); w = 0.25
    b1 = [cm[m]["base"] for m in ms_]; b2 = [cm[m]["zs"] for m in ms_]; b3 = [cm[m]["ind"] for m in ms_]
    ax.bar(xs - w, b1, w, color="0.6", label="粗插值基线")
    ax.bar(xs, b2, w, color="#17becf", label="m=2 模型零样本")
    ax.bar(xs + w, b3, w, color="#1f77b4", label="域内训练（同 m）")
    for i in range(2):
        for dx, v in [(-w, b1[i]), (0, b2[i]), (w, b3[i])]:
            ax.text(xs[i] + dx, v + 0.003, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels(["m=3（粗化 3×）", "m=4（粗化 4×）"])
    ax.set_ylim(0, 0.25); ax.set_ylabel("25 断面 mean relL2")
    ax.set_title("(d) 跨粗化倍数 m 的零样本迁移（m=2 模型直接测 m=3/4）")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")

    out = os.path.join(DOCS, "fig_round16_routeB.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()