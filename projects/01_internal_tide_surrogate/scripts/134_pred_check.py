# -*- coding: utf-8 -*-
"""134_pred_check.py —— 预注册预测的检验图（3 面板）

(a) Δ(col192 − UNet) 对 列相干占比：六个断面，只有一个点为负（r01, 43%）
(b) UNet / col192 / 双线性 三条线：col192 在低相干断面几乎贴住双线性，等于没学到残差
(c) 三条预测断面：预测区间 vs 实测
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in ["PingFang HK", "Hiragino Sans GB", "Arial Unicode MS"]:
    try:
        font_manager.findfont(f, fallback_to_default=False); plt.rcParams["font.family"] = f; break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

R = "results"
rows = json.load(open(os.path.join(R, "predcheck.json")))
rows = sorted(rows, key=lambda r: r["col"])
lab = [r["case"] for r in rows]
col = np.array([r["col"] for r in rows])
d = np.array([r["d"] for r in rows])
unet = np.array([r["unet"] for r in rows])
c192 = np.array([r["col192"] for r in rows])
bil = np.array([r["bil"] for r in rows])

fig = plt.figure(figsize=(14, 4.8))
gs = fig.add_gridspec(1, 3, wspace=.3)

# (a)
ax = fig.add_subplot(gs[0, 0])
ax.axhline(0, color="k", lw=.9)
ax.scatter(col, d, s=70, c=["#08519c" if x < 0 else "#fdae6b" for x in d], edgecolor="k", zorder=3)
for x, y, l in zip(col, d, lab):
    ax.annotate(l, (x, y), textcoords="offset points", xytext=(6, 5), fontsize=8.5)
ax.set_xlabel("时均误差的列相干占比（%）")
ax.set_ylabel("Δ 总误差 = col192 − UNet（%）")
ax.set_title("(a) 只有列相干的 r01 为负", fontsize=11)
ax.grid(alpha=.25)
ax.text(.03, .06, "负 = 列式网络更好", transform=ax.transAxes, fontsize=8, color="#08519c")

# (b)
ax = fig.add_subplot(gs[0, 1])
x = np.arange(len(rows))
ax.plot(x, unet, "o-", color="#08519c", lw=1.8, label="UNet")
ax.plot(x, c192, "s-", color="#a63603", lw=1.8, label="col192")
ax.plot(x, bil, "^:", color="#777777", lw=1.5, label="双线性")
ax.set_xticks(x); ax.set_xticklabels(lab, rotation=35, ha="right", fontsize=8.5)
ax.set_ylabel("体积加权相对 L2（%）")
ax.set_title("(b) 低相干断面：col192 贴住双线性 = 没学到残差", fontsize=11)
ax.legend(fontsize=8, frameon=False); ax.grid(alpha=.25)

# (c)
ax = fig.add_subplot(gs[0, 2])
test = [("r05", 15.4, 18.9, 13.86, 20.42), ("r02", 13.2, 16.7, 11.72, 16.64), ("l13", 30.5, 35.0, 29.01, 32.19)]
for i, (nm, lo, hi, u, c) in enumerate(test):
    ax.plot([i, i], [lo, hi], color="#9ecae1", lw=12, solid_capstyle="butt", zorder=1)
    ax.plot(i - .12, u, "^", color="#08519c", ms=8, zorder=3)
    ax.plot(i + .12, c, "s", color="#a63603", ms=8, zorder=3)
ax.set_xticks(range(3)); ax.set_xticklabels(["r05\n(col 10%)", "r02\n(col 11%)", "l13\n(col 6%)"], fontsize=9)
ax.set_ylabel("体积加权相对 L2（%）")
ax.set_title("(c) 预测区间（蓝带）vs 实测 col192（方）", fontsize=11)
ax.set_ylim(8, 38); ax.grid(axis="y", alpha=.25)
ax.plot([], [], "^", color="#08519c", label="UNet 实测"); ax.plot([], [], "s", color="#a63603", label="col192 实测")
ax.legend(fontsize=8, frameon=False, loc="upper left")

fig.suptitle("预注册预测检验：方向 3/3 命中，区间 2/3 命中；r02 推翻'网格粗/误差光滑'解释", fontsize=12.5, y=1.0)
fig.savefig(os.path.join(R, "pred_check.png"), dpi=160, bbox_inches="tight")
fig.savefig(os.path.join(R, "pred_check.pdf"), bbox_inches="tight")
print("saved results/pred_check.png")
