#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""49_plot_round16_3d.py — 第 16 轮 3D：NY=8 drop 5e-4 跑 12000 步 + NY=16 ILU 预条件探测/3000 步

产出 docs/fig_round16_3d.png
(a) NY=8 三种运行 relL2 vs 步数（基线 1e-3/50 12000、7e-4… 5e-4/50 3000 与 12000、exact 4000）
(b) NY=16 的 ILU 配置 q（对数轴）+ nnz 标注 + NY=8 两条参考线
(c) NY=16（3e-4 / fill100）3000 步 relL2 曲线 vs NY=8 drop 5e-4 3000（若 NY16 日志存在）
"""
import os
import re
import glob

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

_ttf = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
for _f in glob.glob(os.path.join(_ttf, "*.ttf")):
    fm.fontManager.addfont(_f)

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Hiragino Sans GB", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
DOCS = os.path.join(HERE, "docs")
PAT = re.compile(r"^\[\s*(\d+)\]\s+L=([\d.eE+-]+)\s+relL2=([\d.]+)")


def read_curve(name):
    steps, vals = [], []
    with open(os.path.join(RES, name)) as fh:
        for line in fh:
            m = PAT.match(line)
            if m:
                steps.append(int(m.group(1))); vals.append(float(m.group(3)))
    return np.array(steps), np.array(vals)


def main():
    ny8_base = read_curve("pinn3d_ilu_ny8_s12000.log")
    ny8_3k = read_curve("pinn3d_ilu5e4_ny8_s3000.log")
    ny8_12k = read_curve("pinn3d_ilu5e4_ny8_s12000.log")
    exact = read_curve("pinn3d_exact_ny8_s4000.log")
    ny16_file = os.path.join(RES, "pinn3d_ilu3e4f100_ny16_s3000.log")
    ny16 = read_curve("pinn3d_ilu3e4f100_ny16_s3000.log") if os.path.exists(ny16_file) else None

    npan = 3 if ny16 is not None and len(ny16[0]) > 1 else 2
    fig, axs = plt.subplots(1, npan, figsize=(6.2 * npan, 5.4))

    # (a)
    ax = axs[0]
    for (s, v), lab, col, ls in [
        (ny8_base, "NY=8 基线 1e-3/50 12000 步（0.0331）", "0.55", "--"),
        (exact, "NY=8 exact splu 4000 步（0.0241）", "#9467bd", "-."),
        (ny8_3k, "NY=8 5e-4/50 3000 步（0.0408）", "#ff7f0e", ":"),
        (ny8_12k, "NY=8 5e-4/50 12000 步（0.0210）", "#d62728", "-"),
    ]:
        s2 = np.maximum(s, 1); v2 = v.copy()
        ax.semilogy(s2, v2, ls, color=col, lw=2.0 if col == "#d62728" else 1.5, label=lab, ms=3, marker="o" if col == "#d62728" else None)
    ax.axhline(0.05, color="k", lw=0.8, ls=":")
    ax.text(12000, 0.05, " 0.05", va="center", fontsize=8)
    ax.set_xlim(0, 12200); ax.set_ylim(0.018, 0.25)
    ax.set_xlabel("步数"); ax.set_ylabel("3D relL2（log）")
    ax.set_title("(a) NY=8 3D PINN：drop 5e-4 跑 12000 步到 0.0210")
    ax.legend(fontsize=7.2, loc="upper right"); ax.grid(alpha=0.3, which="both")

    # (b) NY16 q bars
    ax = axs[1]
    labs = ["1e-3\nfill 50", "5e-4\nfill 50", "5e-4\nfill 100", "3e-4\nfill 100"]
    qs = [3.196, 4.709, 0.1339, 0.07104]
    nnz = [47.2, 49.1, 82.3, 92.7]
    cols = ["#bbbbbb", "#bbbbbb", "#7fb3d5", "#2ca02c"]
    x = np.arange(4)
    ax.bar(x, qs, color=cols)
    for i in range(4):
        ax.text(i, qs[i] * (1.35 if i < 2 else 2.3), f"q={qs[i]:.3g}\nnnz {nnz[i]}M", ha="center", va="bottom", fontsize=7.5)
    ax.axhline(0.13, color="0.4", ls="--", lw=1)
    ax.text(-0.45, 0.13, " NY=8 基线 0.13", fontsize=7, va="bottom", ha="left", color="0.3")
    ax.axhline(0.086, color="#d62728", ls="--", lw=1)
    ax.text(-0.45, 0.086, " NY=8 5e-4 0.086", fontsize=7, va="top", ha="left", color="#d62728")
    ax.set_yscale("log"); ax.set_ylim(0.04, 30)
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=8)
    ax.set_xlabel("NY=16 的 COLAMD ILU 配置（drop_tol / fill_factor）")
    ax.set_ylabel("q = ‖M⁻¹Ax − x‖/‖x‖（log）")
    ax.set_title("(b) NY=16 预条件探测：fill 是关键（fill50→fill100 降 20 倍）")
    ax.grid(alpha=0.3, axis="y", which="both")

    # (c) NY16 curve
    if npan == 3:
        ax = axs[2]
        s, v = ny16
        ax.semilogy(np.maximum(s, 1), v, "-o", color="#2ca02c", lw=2, ms=3, label=f"NY=16 3e-4/100（{v[-1]:.4f}，{s[-1]} 步）")
        s3, v3 = ny8_3k
        ax.semilogy(np.maximum(s3, 1), v3, "--", color="#ff7f0e", lw=1.5, label=f"NY=8 5e-4/50 3000 步（{v3[-1]:.4f}）")
        ax.axhline(0.05, color="k", lw=0.8, ls=":")
        ax.set_xlim(0, max(s[-1], 3000) + 100); ax.set_ylim(0.018, 0.25)
        ax.set_xlabel("步数"); ax.set_ylabel("3D relL2（log）")
        ax.set_title("(c) NY=16 3000 步 vs NY=8 同预算")
        ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")

    out = os.path.join(DOCS, "fig_round16_3d.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("saved", out)
    print("ny16 last:", None if ny16 is None else (int(ny16[0][-1]), float(ny16[1][-1])))


if __name__ == "__main__":
    main()