#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""144_check_variants.py —— 核对 5 个地形变体与 r09 的量级是否可比。"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Heiti TC", "PingFang SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(PROJ, "results")
CASES = ["r09", "v1", "v3", "v4", "v5", "v6"]
COL = dict(zip(CASES, ["k", "C0", "C1", "C2", "C3", "C4"]))

data = {}
for c in CASES:
    p = os.path.join(PROJ, "data", "ml", "schism_2dv_%s.npz" % c)
    d = np.load(p)
    data[c] = dict(u=d["u"], x=d["x_km"], H=d["H"], z=d["z"].ravel(), t=d["t"])

SEG = [(0, 50), (50, 100), (100, 150), (150, 202)]
print("%-5s %-9s %-9s %-9s %-9s %-9s" % ("case", "|u|max", "0-50", "50-100", "100-150", "150-202"))
summary = {}
for c in CASES:
    d = data[c]
    amp = np.abs(d["u"]).max(axis=(0, 2))          # 沿时间与深度取最大，长度 nx
    row = []
    for a, b in SEG:
        m = (d["x"] >= a) & (d["x"] < b)
        row.append(np.nanmean(amp[m]))
    summary[c] = row
    print("%-5s %-9.3f %-9.3f %-9.3f %-9.3f %-9.3f" % (c, np.abs(d["u"]).max(), *row))

print("\n相对 r09 的比值：")
for c in CASES[1:]:
    r = [summary[c][i] / summary["r09"][i] for i in range(4)]
    print("  %-3s  %s" % (c, "  ".join("%.2f" % v for v in r)))

fig, axes = plt.subplots(2, 1, figsize=(12, 8))
for c in CASES:
    d = data[c]
    amp = np.abs(d["u"]).max(axis=(0, 2))
    axes[0].plot(d["x"], amp, color=COL[c], lw=1.5, label=c)
axes[0].set_ylabel("|u|$_{max}$ (m/s)"); axes[0].legend(ncol=6, fontsize=9)
axes[0].set_title("五个地形变体与 r09 的 M2 振幅包络", fontsize=12); axes[0].grid(alpha=.3)

w = 0.14
xs = np.arange(4)
for i, c in enumerate(CASES):
    axes[1].bar(xs + (i - 2.5) * w, summary[c], w, color=COL[c], label=c, alpha=.85)
axes[1].set_xticks(xs); axes[1].set_xticklabels(["%d-%d km" % s for s in SEG])
axes[1].set_ylabel("分段均值 (m/s)"); axes[1].legend(ncol=6, fontsize=9); axes[1].grid(alpha=.3, axis="y")
axes[1].set_title("分段量级对比", fontsize=12)

fig.tight_layout()
fig.savefig(os.path.join(RES, "variants_magnitude.png"), dpi=140, bbox_inches="tight")
print("\n已写 results/variants_magnitude.png")
