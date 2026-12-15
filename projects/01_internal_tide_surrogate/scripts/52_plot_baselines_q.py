#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""图9：换口径（统一层结 + Q(x)）后三档基线刷新"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Songti SC", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

MS = "/Users/miaorunqiao/mrq/mrqq/haixing/Linear_Internal_Wave_model/new/celt-residual-nn/synthetic/multisection"
FIG = "/Users/miaorunqiao/mrq/mrqq/机器学习/两项目总结_2026-11/图9_换口径后基线刷新.png"
r = json.load(open(os.path.join(MS, "baselines_q.json")))

tags = ["波强迫（旧）", "统一层结+Q(x)（新）"]
short = ["旧：边界入射波", "新：统一层结 + Q(x)"]
keys = [("B0", "#9e9e9e", "B0 纯线性"), ("B1", "#4a6fa5", "B1 单系数"),
        ("F2", "#d62728", "F2 残差网络（组内 z）"), ("oracle", "#2ca02c", "oracle 逐列上界")]
fig, ax = plt.subplots(1, 2, figsize=(11.6, 4.4))
x = np.arange(2); w = 0.19
for j, (k, c, lab) in enumerate(keys):
    vals = [r[t][k] * 1e3 for t in tags]
    ax[0].bar(x + (j - 1.5) * w, vals, w, color=c, label=lab,
              ls="--" if k == "oracle" else "solid", alpha=0.9)
    for xi, v in zip(x + (j - 1.5) * w, vals):
        ax[0].text(xi, v + 0.04, f"{v:.2f}", ha="center", fontsize=7.6)
ax[0].set_xticks(x); ax[0].set_xticklabels(short, fontsize=9.5)
ax[0].set_ylabel("活跃区 RMSE（千分之一，无量纲）")
ax[0].set_title("换口径后线性解本身更接近真值，残差网络的边际收益消失", fontsize=11)
ax[0].legend(fontsize=7.4, ncol=2, loc="upper center")
ax[0].set_ylim(0, 8.2); ax[0].grid(axis="y", alpha=0.25)

win = [r[t]["win_F2"] for t in tags]
ax[1].bar([0, 1], win, 0.5, color="#d62728", alpha=0.85)
ax[1].axhline(22.5, color="#777", ls="--", lw=1.2)
ax[1].text(0.5, 24, "22.5/45 = 打平单系数", ha="center", fontsize=8.5, color="#777")
for i, v in enumerate(win):
    ax[1].text(i, v + 0.9, f"{int(v)}/45", ha="center", fontsize=10)
ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(short, fontsize=9.5)
ax[1].set_ylabel("45 条断面里胜单系数的条数")
ax[1].set_title("胜面：41/45 降到 29/45（新口径下网络不再稳定占优）", fontsize=11)
ax[1].set_ylim(0, 50); ax[1].grid(axis="y", alpha=0.25)

fig.tight_layout(); fig.savefig(FIG, dpi=180)
print("->", FIG)
