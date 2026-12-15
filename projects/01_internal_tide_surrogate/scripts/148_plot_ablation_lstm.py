#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""148_plot_ablation_lstm.py —— 消融 + LSTM 结果汇总图。"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Heiti TC", "PingFang SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(PROJ, "results")
ab = json.load(open(os.path.join(RES, "ablation_loo.json")))
st = np.load(os.path.join(PROJ, "data", "ml", "train_multisection_loo_v1345.npz"))
ls = np.load(os.path.join(PROJ, "data", "ml", "lstm_r09.npz"))

fig = plt.figure(figsize=(14, 9))
gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.28)

# 1 消融 R2
order = ["all", "no_celt", "no_slope", "no_n2", "no_H", "no_x", "celt+geom", "only_celt"]
lab = {"all": "全部", "no_celt": "去CELT", "no_slope": "去坡度", "no_n2": "去层结",
       "no_H": "去水深", "no_x": "去位置x", "celt+geom": "仅几何+CELT", "only_celt": "仅CELT"}
ax = fig.add_subplot(gs[0, 0])
v = [ab[k]["r2"] for k in order]
cols = ["#2ca02c" if k in ("all",) else ("#d62728" if ab[k]["r2"] < 0.7 else "#1f77b4") for k in order]
ax.barh(range(len(order)), v, color=cols, alpha=.85)
ax.set_yticks(range(len(order))); ax.set_yticklabels([lab[k] for k in order], fontsize=9)
ax.invert_yaxis(); ax.set_xlabel("R² (r09 留出)")
ax.axvline(ab["all"]["r2"], color="k", ls="--", lw=1)
ax.grid(alpha=.3, axis="x")
for i, k in enumerate(order):
    ax.text(v[i] + .01, i, "%.3f" % v[i], va="center", fontsize=8)
ax.set_title("特征消融", fontsize=11)

# 2 模型对比
ax = fig.add_subplot(gs[0, 1])
names = ["CELT", "静态MLP", "LSTM"]
r2s = [1 - ((st["cel"] - st["y"]) ** 2).sum() / ((st["y"] - st["y"].mean()) ** 2).sum(),
       1 - ((st["pred"] - st["y"]) ** 2).sum() / ((st["y"] - st["y"].mean()) ** 2).sum(),
       1 - ((ls["pred"] - ls["y"]) ** 2).sum() / ((ls["y"] - ls["y"].mean()) ** 2).sum()]
ax.bar(names, r2s, color=["C1", "C0", "C2"], alpha=.85)
for i, r in enumerate(r2s):
    ax.text(i, r + .03 if r > 0 else r - .1, "%.3f" % r, ha="center", fontsize=11, fontweight="bold")
ax.axhline(0, color="k", lw=1)
ax.set_ylabel("R²"); ax.grid(alpha=.3, axis="y")
ax.set_title("三种方案对比（r09 留出）", fontsize=11)

# 3 LSTM 散点
ax = fig.add_subplot(gs[0, 2])
ax.hexbin(np.abs(ls["y"]), np.abs(ls["pred"]), gridsize=50, cmap="Greens", mincnt=1, norm=LogNorm())
lim = np.nanpercentile(np.abs(ls["y"]), 99.5)
ax.plot([0, lim], [0, lim], "r--", lw=1)
ax.set_xlim(0, lim); ax.set_ylim(0, lim)
ax.set_title("LSTM 预测 vs SCHISM  R²=%.3f" % r2s[2], fontsize=11)
ax.set_xlabel("SCHISM |u|"); ax.set_ylabel("LSTM |u|")

# 4/5 时间序列对比（某位置）
ax = fig.add_subplot(gs[1, :2])
nw, nx, nzs = int(ls["nwin"]), int(ls["nx"]), int(ls["nzs"])
k, dzz = int(ls["k"]), int(ls["dz"])
y = ls["y"].reshape(nw, nx, nzs)
p = ls["pred"].reshape(nw, nx, nzs)
# 选深端、中层
for (ix, iz, nm) in [(20, nzs // 3, "x=20km 中层"), (100, nzs // 3, "x=100km 中层")]:
    ax.plot(y[:, ix, iz], "k-", lw=1.4, label="SCHISM %s" % nm, alpha=.85)
    ax.plot(p[:, ix, iz], "C2--", lw=1.4, label="LSTM %s" % nm, alpha=.85)
    break
ax.set_xlabel("时间窗序号"); ax.set_ylabel("|u| (归一化)")
ax.legend(fontsize=9); ax.grid(alpha=.3)
ax.set_title("单点时间序列：LSTM 能否跟住相位", fontsize=11)

# 6 误差随深度（LSTM）
ax = fig.add_subplot(gs[1, 2])
res = []
for j in range(nzs):
    e1 = np.median(np.abs(p[:, :, j] - y[:, :, j]) / np.maximum(np.abs(y[:, :, j]), 1e-3))
    res.append(e1)
ax.plot(res, range(len(res)), "C2-", lw=1.6)
ax.set_xscale("log"); ax.set_ylabel("垂向层序号"); ax.set_xlabel("|相对误差| 中位")
ax.grid(alpha=.3, which="both")
ax.set_title("静态MLP 误差随深度", fontsize=10)
ax.invert_yaxis()

fig.suptitle("特征消融 + 时空 LSTM（训练 v1/v3/v4/v5，测试 r09）", fontsize=13, y=.98)
fig.savefig(os.path.join(RES, "ablation_lstm.png"), dpi=140, bbox_inches="tight")
print("已写 results/ablation_lstm.png")
print("CELT R2=%.3f  静态MLP R2=%.3f  LSTM R2=%.3f" % tuple(r2s))
