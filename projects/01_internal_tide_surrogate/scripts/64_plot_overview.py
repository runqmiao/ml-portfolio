#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
64_plot_overview.py
两项目总览四联图（面试用一页纸）：
  (a) LSTM：四范式长缺口 RMSE
  (b) CELT：45 断面四档误差，旧/新口径
  (c) 门控 E1–E6：误差与胜面
  (d) 残差网络相对线性骨架的增益：三种口径
用法：~/anaconda3/envs/ML/bin/python scripts/64_plot_overview.py
"""
import os, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Songti SC", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
FIG = os.path.normpath(os.path.join(PROJ, "..", "..", "..", "..", "机器学习", "两项目总结_2026-11"))

fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.6))

# (a) LSTM
ax = axes[0, 0]
names = ["递归 LSTM\n（已弃用）", "整块·单通道", "整块·三通道\n（默认）", "整块·短缺口"]
vals = [1.014, 0.540, 0.477, 0.169]
cols = ["#bdc3c7", "#7fb3d5", "#2c7fb8", "#27ae60"]
b = ax.bar(names, vals, color=cols, width=0.62)
ax.axhline(0.532, color="#c0392b", ls=":", lw=1.0)
ax.text(3.35, 0.545, "纯调和 0.532", color="#c0392b", fontsize=9, ha="right")
for r, v in zip(b, vals):
    ax.text(r.get_x() + r.get_width() / 2, v + 0.02, "%.3f" % v, ha="center", fontsize=9)
ax.set_ylabel("长缺口 RMSE (m)"); ax.set_ylim(0, 1.15)
ax.set_title("(a) LSTM 潮位补全：四范式", fontsize=12, loc="left")

# (b) CELT 45 断面
ax = axes[0, 1]
old = json.load(open(os.path.join(PROJ, "synthetic/multisection/baselines_q.json")))
o = old["波强迫（旧）"]; n = old["统一层结+Q(x)（新）"]
labels = ["B0 单系数", "B1 +β", "F2 特征", "Oracle"]
xo = np.arange(4); w = 0.36
ax.bar(xo - w / 2, [o["B0"] * 1e3, o["B1"] * 1e3, o["F2"] * 1e3, o["oracle"] * 1e3], width=w,
       color="#95a5a6", label="旧口径（波强迫）")
ax.bar(xo + w / 2, [n["B0"] * 1e3, n["B1"] * 1e3, n["F2"] * 1e3, n["oracle"] * 1e3], width=w,
       color="#2c7fb8", label="新口径（统一层结+Q(x)）")
ax.set_xticks(xo); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("活跃区 RMSE（千分之一 m/s）")
ax.legend(fontsize=9, frameon=False)
ax.set_title("(b) CELT 残差网络：45 断面留一折", fontsize=12, loc="left")

# (c) 门控
ax = axes[1, 0]
g = json.load(open(os.path.join(PROJ, "synthetic/multisection/criticality_gating.json")))
ks = [k for k in g if k.startswith("E")]
lab = ["E1\n基线", "E2\n加权", "E3\n位置特征", "E4\n临界硬门控", "E5\n0.2L 门控", "E6\n并集"]
act = [g[k]["oof_act"] * 1e3 for k in ks]; win = [g[k]["win"] for k in ks]
xx = np.arange(len(ks))
bars = ax.bar(xx, act, color=["#95a5a6", "#95a5a6", "#95a5a6", "#e74c3c", "#27ae60", "#95a5a6"], width=0.55)
ax.set_ylim(0, 6.2); ax.set_ylabel("活跃区 RMSE（千分之一）")
ax2 = ax.twinx()
ax2.plot(xx, win, "o-", color="#2c3e50", lw=1.2, ms=5)
ax2.set_ylabel("胜过线性的断面数 /45", color="#2c3e50"); ax2.set_ylim(0, 48)
ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=8.5)
for i, (a_, w_) in enumerate(zip(act, win)):
    ax.text(i, a_ + 0.02, "%.1f" % a_, ha="center", fontsize=8.5)
    ax2.text(i, w_ + 1.2, "%d" % w_, ha="center", fontsize=8.5, color="#2c3e50")
ax.set_title("(c) 临界性/距离门控：E5 最优（42/45）", fontsize=12, loc="left")

# (d) 增益
ax = axes[1, 1]
cats = ["旧口径\n波强迫", "新口径\n统一层结+Q(x)", "距离门控\n0.2L"]
gains = [-22.5, +1.2, -9.1]
colors = ["#c0392b", "#7f8c8d", "#27ae60"]
b = ax.barh(cats, gains, color=colors, height=0.5)
ax.axvline(0, color="0.4", lw=1.0)
for r, v in zip(b, gains):
    ax.text(v + (1.2 if v > 0 else -1.2), r.get_y() + r.get_height() / 2, "%+.1f%%" % v,
            va="center", ha="left" if v > 0 else "right", fontsize=10)
ax.set_xlim(-30, 12); ax.set_xlabel("残差网络相对线性骨架的误差变化 (%)")
ax.set_title("(d) 增益取决于骨架本身错多少", fontsize=12, loc="left")

for ax in axes.ravel():
    ax.grid(alpha=0.22, lw=0.5)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
fig.tight_layout()
out = os.path.join(FIG, "图14_两项目总览.png")
fig.savefig(out, dpi=170, bbox_inches="tight")
print("已保存:", out)
