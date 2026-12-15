#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""145_plot_multisection.py —— 多断面留出训练结果图。"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Heiti TC", "PingFang SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(PROJ, "results")
d = np.load(os.path.join(PROJ, "data", "ml", "train_multisection_loo_v1345.npz"))
y, p, c = d["y"], d["pred"], d["cel"]
x, zH, H, slp = d["x"], d["zH"], d["H"], d["slope"]

fig = plt.figure(figsize=(14, 10))
gs = fig.add_gridspec(2, 3, hspace=0.32, wspace=0.3)

# 1 散点：网络
ax = fig.add_subplot(gs[0, 0])
ax.hexbin(np.abs(y), np.abs(p), gridsize=50, cmap="Blues", mincnt=1, norm=LogNorm())
lim = np.nanpercentile(np.abs(y), 99.5)
ax.plot([0, lim], [0, lim], "r--", lw=1)
ax.set_xlim(0, lim); ax.set_ylim(0, lim)
r2 = 1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
ax.set_title("网络预测 vs SCHISM   R²=%.3f" % r2, fontsize=11)
ax.set_xlabel("SCHISM |u|"); ax.set_ylabel("网络 |u|")

# 2 散点：CELT
ax = fig.add_subplot(gs[0, 1])
ax.plot(np.abs(y), np.abs(c), ".", ms=1.5, alpha=.25, color="C1")
ax.plot([0, lim], [0, lim], "r--", lw=1)
ax.set_xlim(0, lim); ax.set_ylim(0, lim)
r2c = 1 - ((c - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
ax.set_title("CELT 基线 vs SCHISM   R²=%.3f" % r2c, fontsize=11)
ax.set_xlabel("SCHISM |u|"); ax.set_ylabel("CELT |u|")

# 3 分段柱状
ax = fig.add_subplot(gs[0, 2])
seg = [(0, .25, "深端"), (.25, .6, "中段"), (.6, .8, "坡折"), (.8, 1.01, "浅端")]
L = x.max()
rn, rc = [], []
for a, b, _ in seg:
    m = (x >= a * L) & (x < b * L)
    rn.append(np.median(np.abs(p[m] - y[m]) / np.maximum(np.abs(y[m]), 1e-3)))
    rc.append(np.median(np.abs(c[m] - y[m]) / np.maximum(np.abs(y[m]), 1e-3)))
xs = np.arange(4)
ax.bar(xs - .2, rc, .4, label="CELT 基线", color="C1", alpha=.8)
ax.bar(xs + .2, rn, .4, label="网络", color="C0", alpha=.85)
ax.set_xticks(xs); ax.set_xticklabels([s[2] for s in seg])
ax.set_ylabel("|相对误差| 中位"); ax.legend(fontsize=9); ax.grid(alpha=.3, axis="y")
ax.set_title("分区误差对比", fontsize=11)

# 4 误差随 x 分布
ax = fig.add_subplot(gs[1, :])
bins = np.linspace(0, L, 60)
idx = np.digitize(x, bins) - 1
mn, mc = [], []
for k in range(len(bins) - 1):
    m = idx == k
    if m.any():
        mn.append(np.median(np.abs(p[m] - y[m]) / np.maximum(np.abs(y[m]), 1e-3)))
        mc.append(np.median(np.abs(c[m] - y[m]) / np.maximum(np.abs(y[m]), 1e-3)))
    else:
        mn.append(np.nan); mc.append(np.nan)
xm = .5 * (bins[1:] + bins[:-1])
ax.plot(xm, mc, color="C1", lw=1.8, label="CELT 基线")
ax.plot(xm, mn, color="C0", lw=1.8, label="网络")
ax.set_yscale("log"); ax.set_xlabel("x (km)"); ax.set_ylabel("|相对误差| 中位")
ax.legend(fontsize=10); ax.grid(alpha=.3, which="both")
ax.set_title("沿断面误差分布（测试断面 r09，未参与训练）", fontsize=11)
ax2 = ax.twinx()
ax2.fill_between(xm, 0, np.interp(xm, x, H) , color="gray", alpha=.12)
ax2.set_ylabel("水深 (m)", color="gray"); ax2.invert_yaxis()

fig.suptitle("多断面残差学习：v1/v3/v4/v5 训练 → r09 留出测试", fontsize=13, y=.98)
fig.savefig(os.path.join(RES, "multisection_loo.png"), dpi=140, bbox_inches="tight")
print("已写 results/multisection_loo.png")
print("网络 R2=%.3f  CELT R2=%.3f" % (r2, r2c))
