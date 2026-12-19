#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""52_plot_round17_ny16.py — 第 17 轮：NY=16 跑 12000 步 → docs/fig_round17_ny16.png

(a) relL2 曲线：NY16 12000（3e-4/fill100）、NY16 3000、NY8 5e-4 12000、NY8 基线 1e-3 12000、NY8 exact 4000
(b) 各运行终值柱状图（标 0.02 / 0.05 线）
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
    for ln in open(os.path.join(RES, name), errors="ignore"):
        m = PAT.match(ln)
        if m:
            steps.append(int(m.group(1))); vals.append(float(m.group(3)))
    return np.array(steps), np.array(vals)


def main():
    runs = [
        ("pinn3d_ilu_ny8_s12000.log", "NY=8 基线 1e-3/50 12000 步", "0.55", "--"),
        ("pinn3d_exact_ny8_s4000.log", "NY=8 exact splu 4000 步", "#9467bd", "-."),
        ("pinn3d_ilu5e4_ny8_s3000.log", "NY=8 5e-4/50 3000 步", "#ff7f0e", ":"),
        ("pinn3d_ilu5e4_ny8_s12000.log", "NY=8 5e-4/50 12000 步", "#ff7f0e", "-"),
        ("pinn3d_ilu3e4f100_ny16_s3000.log", "NY=16 3e-4/100 3000 步", "#2ca02c", "--"),
        ("pinn3d_ilu3e4f100_ny16_s12000.log", "NY=16 3e-4/100 12000 步", "#d62728", "-"),
    ]
    final = {}
    for fn, lab, col, ls in runs:
        final[fn] = read_curve(fn)[1][-1]

    fig, axs = plt.subplots(1, 2, figsize=(14.5, 5.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axs[0]
    for fn, lab, col, ls in runs:
        s, v = read_curve(fn)
        s2 = np.maximum(s, 1)
        ax.semilogy(s2, v, ls, color=col, lw=2.4 if fn.endswith("ny16_s12000.log") else 1.5,
                    marker="o" if fn.endswith("ny16_s12000.log") else None, ms=3,
                    label=f"{lab}（{v[-1]:.4f}）")
    ax.axhline(0.02, color="k", lw=0.9, ls=":")
    ax.text(30, 0.0205, "0.02", fontsize=8)
    ax.set_xlim(0, 12200); ax.set_ylim(0.018, 0.3)
    ax.set_xlabel("步数"); ax.set_ylabel("3D relL2（log）")
    ax.set_title("(a) 3D PINN relL2 曲线：NY=16 跑 12000 步")
    ax.legend(fontsize=7.2, loc="upper right"); ax.grid(alpha=0.3, which="both")

    ax = axs[1]
    names = ["NY8 基线\n1e-3/50\n12000", "NY8\nexact\n4000", "NY8\n5e-4/50\n3000", "NY8\n5e-4/50\n12000",
             "NY16\n3e-4/100\n3000", "NY16\n3e-4/100\n12000"]
    vals = [final["pinn3d_ilu_ny8_s12000.log"], final["pinn3d_exact_ny8_s4000.log"],
            final["pinn3d_ilu5e4_ny8_s3000.log"], final["pinn3d_ilu5e4_ny8_s12000.log"],
            final["pinn3d_ilu3e4f100_ny16_s3000.log"], final["pinn3d_ilu3e4f100_ny16_s12000.log"]]
    cols = ["0.6", "#9467bd", "#ff7f0e", "#ff7f0e", "#2ca02c", "#d62728"]
    x = np.arange(6)
    ax.bar(x, vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.0006, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(0.02, color="k", ls=":", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=7.5)
    ax.set_ylim(0, 0.052); ax.set_ylabel("终值 relL2")
    ax.set_title("(b) 3D 各运行终值（NY=16 12000 步 vs 其他）")
    ax.grid(alpha=0.3, axis="y")

    out = os.path.join(DOCS, "fig_round17_ny16.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("saved", out, {k: round(v, 4) for k, v in final.items()})


if __name__ == "__main__":
    main()