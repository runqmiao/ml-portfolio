#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""图10：临界性/浅化带门控的检验"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Songti SC", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

MS = "/Users/miaorunqiao/mrq/mrqq/haixing/Linear_Internal_Wave_model/new/celt-residual-nn/synthetic/multisection"
FIG = "/Users/miaorunqiao/mrq/mrqq/机器学习/两项目总结_2026-11/图10_临界性与浅化带门控.png"
r = json.load(open(os.path.join(MS, "criticality_gating.json")))
keys = [k for k in r if k.startswith("E")]
labels = [k.split(" ", 1)[0] for k in keys]
names = [k.split(" ", 1)[1] if " " in k else k for k in keys]
act = [r[k]["oof_act"] * 1e3 for k in keys]
glo = [r[k]["oof_global"] * 1e3 for k in keys]
win = [r[k]["win"] for k in keys]

fig, ax = plt.subplots(1, 2, figsize=(12.2, 4.6))
x = np.arange(len(keys)); w = 0.36
ax[0].bar(x - w / 2, act, w, color="#d62728", alpha=0.85, label="活跃区 RMSE")
ax[0].bar(x + w / 2, glo, w, color="#4a6fa5", alpha=0.85, label="全场 RMSE")
for xi, v in zip(x - w / 2, act):
    ax[0].text(xi, v + 0.08, f"{v:.2f}", ha="center", fontsize=7.2, rotation=90)
for xi, v in zip(x + w / 2, glo):
    ax[0].text(xi, v + 0.08, f"{v:.2f}", ha="center", fontsize=7.2, rotation=90)
ax[0].set_xticks(x); ax[0].set_xticklabels(labels, fontsize=9)
ax[0].set_ylabel("RMSE（千分之一，无量纲）")
ax[0].set_title("门控/加权对误差的影响（E5=距离门控最好）", fontsize=11)
ax[0].legend(fontsize=8, loc="upper right"); ax[0].set_ylim(0, 9.5)
ax[0].grid(axis="y", alpha=0.25)

ax[1].bar(x, win, 0.55, color=["#9e9e9e"] + ["#d62728"] * (len(keys) - 1), alpha=0.85)
ax[1].axhline(22.5, color="#777", ls="--", lw=1.2)
ax[1].text(2.2, 23.4, "22.5/45 = 打平 B1", fontsize=8, color="#777", ha="center")
for xi, v in zip(x, win):
    ax[1].text(xi, v + 0.8, f"{v}/45", ha="center", fontsize=8.5)
ax[1].set_xticks(x); ax[1].set_xticklabels(labels, fontsize=9)
ax[1].set_ylabel("45 条断面里胜 B1 的条数")
ax[1].set_title("胜面：只有距离门控（E5）明显超过基线", fontsize=11)
ax[1].set_ylim(0, 50); ax[1].grid(axis="y", alpha=0.25)

fig.tight_layout(); fig.savefig(FIG, dpi=180)
print("->", FIG)
