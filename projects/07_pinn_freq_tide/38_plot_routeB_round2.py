#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""38_plot_routeB_round2.py — 路线 B 第二轮：物理项（plain / 预条件 pre）对比 + 粗化倍数 2×/3×/4× 曲线。

数据: results/pino_*_f{0..4}_s1200_w12.npz（均 5 折留出），results/b_dataset_e10[_m3|_m4].npz
(a) m=2：baseline / data-only / pino-plain / pino-pre 的 mean、median 柱状
(b) 粗化倍数 2×/3×/4×：粗插值基线 vs UNet data-only 的 mean / median
(c) m=4 逐断面散点：基线 vs UNet data-only
(d) 训练曲线（5 折平均）：m=2/3/4
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Hiragino Sans GB", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
DOCS = os.path.join(HERE, "docs")
NS = 25


def load_agg(prefix_npz):
    """prefix_npz: 'pino_data_f{f}_s1200_w12' 形式的模板；返回 base(25), pred(25), hist(5, n, 3)."""
    base = np.zeros(NS); pred = np.zeros(NS); hists = []
    for f in range(5):
        z = np.load(os.path.join(RES, prefix_npz.format(f=f) + ".npz"))
        ti = list(z["test_idx"])
        base[ti] = z["rel_base"]; pred[ti] = z["rel_pred"]
        hists.append(z["hist"])
    return base, pred, np.array(hists)


def base_of(dataname):
    d = np.load(os.path.join(RES, dataname))
    wet = d["wet"].astype(bool); fine = d["fine"].astype(np.complex128); c = d["coarse_interp"].astype(np.complex128)
    return np.array([np.linalg.norm((c[i] - fine[i])[wet[i]]) / np.linalg.norm(fine[i][wet[i]]) for i in range(NS)])


def main():
    b2 = base_of("b_dataset_e10.npz"); b3 = base_of("b_dataset_e10_m3.npz"); b4 = base_of("b_dataset_e10_m4.npz")
    _, d2, h2 = load_agg("pino_data_f{f}_s1200_w12")
    _, p2, _ = load_agg("pino_pino_f{f}_s1200_w12")
    _, q2, _ = load_agg("pino_pre_f{f}_s1200_w12")
    _, d3, h3 = load_agg("pino_data_m3_f{f}_s1200_w12")
    _, d4, h4 = load_agg("pino_data_m4_f{f}_s1200_w12")
    assert np.allclose(b2, b2, atol=1e-6)

    print(f"m=2 base {b2.mean():.4f}/{np.median(b2):.4f} data {d2.mean():.4f}/{np.median(d2):.4f} "
          f"plain {p2.mean():.4f}/{np.median(p2):.4f} pre {q2.mean():.4f}/{np.median(q2):.4f}")
    print(f"m=3 base {b3.mean():.4f}/{np.median(b3):.4f} data {d3.mean():.4f}/{np.median(d3):.4f}")
    print(f"m=4 base {b4.mean():.4f}/{np.median(b4):.4f} data {d4.mean():.4f}/{np.median(d4):.4f}")
    print("improved m3:", int((d3 < b3).sum()), "/25  m4:", int((d4 < b4).sum()), "/25")

    fig, axs = plt.subplots(2, 2, figsize=(13, 10))

    # (a) 物理项对比
    ax = axs[0, 0]
    names = ["粗插值基线", "data-only", "PINO-plain", "PINO-pre"]
    means = [b2.mean(), d2.mean(), p2.mean(), q2.mean()]
    meds = [np.median(b2), np.median(d2), np.median(p2), np.median(q2)]
    xs = np.arange(4)
    ax.bar(xs - 0.18, means, 0.36, color="#7f7f7f", label="mean")
    ax.bar(xs + 0.18, meds, 0.36, color="#2ca02c", label="median")
    for i, v in enumerate(means):
        ax.text(i - 0.18, v + 0.001, f"{v:.4f}", ha="center", fontsize=8)
    for i, v in enumerate(meds):
        ax.text(i + 0.18, v + 0.001, f"{v:.4f}", ha="center", fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("留出 relL2（25 断面，2× 粗化）")
    ax.set_title("(a) m=2：data-only 与两种 PDE 残差项（λ=3e-4 / 3e-3）")
    ax.legend(fontsize=9); ax.grid(alpha=0.3, axis="y"); ax.set_ylim(0, 0.095)

    # (b) 粗化倍数曲线
    ax = axs[0, 1]
    ms = [2, 3, 4]
    bm = [b2.mean(), b3.mean(), b4.mean()]; bmd = [np.median(b2), np.median(b3), np.median(b4)]
    dm = [d2.mean(), d3.mean(), d4.mean()]; dmd = [np.median(d2), np.median(d3), np.median(d4)]
    ax.plot(ms, bm, "o-", color="#7f7f7f", label="基线 mean")
    ax.plot(ms, bmd, "o--", color="#bbbbbb", label="基线 median")
    ax.plot(ms, dm, "s-", color="#1f77b4", label="UNet data-only mean")
    ax.plot(ms, dmd, "s--", color="#9ecae1", label="UNet data-only median")
    for m, v in zip(ms, dm):
        ax.text(m, v - 0.012, f"{v:.3f}", ha="center", fontsize=8, color="#1f77b4")
    for m, v in zip(ms, bm):
        ax.text(m, v + 0.006, f"{v:.3f}", ha="center", fontsize=8, color="#555555")
    ax.set_xticks(ms); ax.set_xlabel("粗化倍数 m（粗网格 = 细网格 / m）")
    ax.set_ylabel("留出 relL2")
    ax.set_title("(b) 粗化倍数 2×/3×/4×：基线 vs UNet data-only（5 折 25 断面）")
    ax.set_ylim(0, 0.26); ax.grid(alpha=0.3); ax.legend(fontsize=8)

    # (c) m=4 散点
    ax = axs[1, 0]
    ax.plot([0, 0.8], [0, 0.8], "k--", lw=1, alpha=0.5)
    ax.scatter(b4, d4, s=46, c="#1f77b4", label="m=4 UNet data-only")
    ax.scatter(b3, d3, s=26, c="#ff7f0e", marker="^", alpha=0.7, label="m=3 UNet data-only")
    ax.set_xlabel("基线 relL2（m× 粗网格 FD 插值）")
    ax.set_ylabel("留出断面预测 relL2")
    ax.set_title("(c) 逐断面：基线 vs 预测（对角线=无改进）")
    ax.grid(alpha=0.3); ax.legend(fontsize=9)
    ax.set_xlim(0.05, 0.8); ax.set_ylim(0.05, 0.8)

    # (d) 训练曲线
    ax = axs[1, 1]
    for h, col, nm in [(h2, "#1f77b4", "m=2"), (h3, "#2ca02c", "m=3"), (h4, "#d62728", "m=4")]:
        steps = h[0][:, 0]; vals = h[:, :, 2].mean(0)
        ax.plot(steps, vals, color=col, lw=1.8, label=f"{nm} 5 折均值")
    ax.set_xlabel("step"); ax.set_ylabel("test relL2（5 折平均）")
    ax.set_title("(d) UNet data-only 训练曲线：m=2/3/4")
    ax.grid(alpha=0.3); ax.legend(fontsize=9)

    fig.tight_layout()
    out = os.path.join(DOCS, "fig_routeB_scaling.png")
    fig.savefig(out, dpi=140)
    print("saved", out)


if __name__ == "__main__":
    main()