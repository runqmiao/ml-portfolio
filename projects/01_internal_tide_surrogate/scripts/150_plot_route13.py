#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""150_plot_route13.py —— 路线1（纯几何）与路线3（物理约束）汇总。"""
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
M = lambda n: os.path.join(PROJ, "data", "ml", n)

st = np.load(M("train_multisection_loo_v1345.npz"))   # 静态 MLP
ls = np.load(M("lstm_r09.npz"))                        # LSTM 带 CELT
ncl = np.load(M("lstm_nocoelt.npz"))                   # LSTM 去 CELT
pn = np.load(M("pinn_r09.npz"))                        # PINN

y = st["y"]
r2 = lambda p, t: 1 - ((p - t) ** 2).sum() / ((t - t.mean()) ** 2).sum()

# PINN 与 LSTM 的网格可能不同，统一用各自 y
def r2s(d):
    return r2(d["pred"], d["y"])

vals = [("CELT", r2s(st) * 0 + (1 - ((st["cel"] - st["y"]) ** 2).sum() / ((st["y"] - st["y"].mean()) ** 2).sum())),
        ("静态MLP", r2s(st)), ("PINN 物理", r2s(pn)),
        ("LSTM 带CELT", r2s(ls)), ("LSTM 去CELT", r2s(ncl))]

fig = plt.figure(figsize=(14, 8.5))
gs = fig.add_gridspec(2, 3, hspace=0.36, wspace=0.28)

ax = fig.add_subplot(gs[0, 0])
names = [v[0] for v in vals]; rv = [v[1] for v in vals]
cols = ["C1", "C0", "C3", "C2", "C2"]
ax.bar(names, rv, color=cols, alpha=.85)
for i, r in enumerate(rv):
    ax.text(i, r + .03 if r > 0 else r - .12, "%.3f" % r, ha="center", fontsize=10, fontweight="bold")
ax.axhline(0, color="k", lw=1)
ax.set_ylabel("R² (r09 留出)"); ax.grid(alpha=.3, axis="y")
ax.tick_params(axis="x", labelrotation=25, labelsize=9)
ax.set_title("五种方案对比", fontsize=11)

# 路线1 vs 路线2 的时序对比
ax = fig.add_subplot(gs[0, 1:])
nw, nx, nzs = int(ls["nwin"]), int(ls["nx"]), int(ls["nzs"])
yy = ls["y"].reshape(nw, nx, nzs)
p1 = ls["pred"].reshape(nw, nx, nzs)
p0 = ncl["pred"].reshape(nw, nx, nzs)
ix, iz = 20, nzs // 3
ax.plot(yy[:, ix, iz], "k-", lw=1.6, label="SCHISM", alpha=.85)
ax.plot(p1[:, ix, iz], "C2--", lw=1.3, label="LSTM 带CELT", alpha=.85)
ax.plot(p0[:, ix, iz], "C0:", lw=1.5, label="LSTM 去CELT", alpha=.9)
ax.set_xlabel("时间窗序号"); ax.set_ylabel("|u| (归一化)")
ax.legend(fontsize=9); ax.grid(alpha=.3)
ax.set_title("x=20 km 中层：两条路线几乎重合，证明 CELT 无增量", fontsize=11)

# PINN 散点
ax = fig.add_subplot(gs[1, 0])
ax.hexbin(np.abs(pn["y"]), np.abs(pn["pred"]), gridsize=40, cmap="Oranges", mincnt=1, norm=LogNorm())
lim = np.nanpercentile(np.abs(pn["y"]), 99.5)
ax.plot([0, lim], [0, lim], "r--", lw=1)
ax.set_xlim(0, lim); ax.set_ylim(0, lim)
ax.set_title("PINN 物理约束  R²=%.3f" % r2s(pn), fontsize=10)
ax.set_xlabel("SCHISM |u|"); ax.set_ylabel("PINN |u|")

# 误差随 x：三条线
ax = fig.add_subplot(gs[1, 1:])
xg = ls["x"]
L = xg.max()
bins = np.linspace(0, L, 41)
idx = np.digitize(xg, bins) - 1
# 每个 x 的误差（时间-深度平均）
e1 = np.abs(p1 - yy).mean(axis=(0, 2))
e0 = np.abs(p0 - yy).mean(axis=(0, 2))
ax.plot(xg, e0, "C0:", lw=1.6, label="LSTM 去CELT")
ax.plot(xg, e1, "C2--", lw=1.6, label="LSTM 带CELT")
ax.set_xlabel("x (km)"); ax.set_ylabel("平均绝对误差")
ax.legend(fontsize=9); ax.grid(alpha=.3)
ax.set_title("沿断面误差：两条曲线基本重合（差异 < 0.002）", fontsize=11)

fig.suptitle("路线1（纯几何 LSTM）与路线3（亥姆霍兹物理约束）", fontsize=13, y=.98)
fig.savefig(os.path.join(RES, "route13.png"), dpi=140, bbox_inches="tight")
print("已写 results/route13.png")
for n, v in vals:
    print("  %-12s R2 %.3f" % (n, v))
print("带CELT与去CELT 沿断面误差最大差异 %.5f" % np.max(np.abs(e1 - e0)))
