#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""图6：输出空间实验（加性残差 vs 乘性残差），45 条断面留断面 5 折"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Songti SC", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MS = os.path.join(ROOT, "synthetic", "multisection")
FIG = "/Users/miaorunqiao/mrq/mrqq/机器学习/两项目总结_2026-11/图6_输出空间实验.png"

m = json.load(open(os.path.join(MS, "multi_metrics_v2.json")))
d = np.load(os.path.join(MS, "multi_pred_v2.npz"))
Ere, act, b1, mul = d["Ere"], d["active"], d["eps_B1"], d["eps_mul"]
b0 = np.zeros_like(Ere)
add = d["eps_add"]

def act_rmse(p, i):
    return float(np.sqrt(np.mean((p[i][act[i]] - Ere[i][act[i]]) ** 2)))
n = Ere.shape[0]
err_b0 = np.array([act_rmse(b0, i) for i in range(n)])
err_b1 = np.array([act_rmse(b1, i) for i in range(n)])
err_ad = np.array([act_rmse(add, i) for i in range(n)])
err_mu = np.array([act_rmse(mul, i) for i in range(n)])
name = d["fold_of"]

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.1, 1]})

cols = ["#999999", "#4a6fa5", "#2ca02c", "#d62728"]
labels = ["零修正\nB0", "全局单系数\nB1", "加性残差 NN\n（原方案）", "乘性残差 NN\nα(x)·|L|L（新）"]
means = [err_b0.mean(), err_b1.mean(), err_ad.mean(), err_mu.mean()]
bars = ax[0].bar(range(4), means, color=cols, width=0.62)
for i, v in enumerate(means):
    ax[0].text(i, v * 1.015, f"{v:.4f}", ha="center", va="bottom", fontsize=9)
ax[0].axhline(np.array([act_rmse(d["eps_B2"], i) for i in range(n)]).mean(), ls="--",
              color="#666", lw=1.2)
ax[0].text(0.02, 0.88, "虚线 = 逐列 oracle α(x) 上界（偷看真值）", transform=ax[0].transAxes,
           fontsize=8, color="#666", va="top")
ax[0].set_xticks(range(4)); ax[0].set_xticklabels(labels, fontsize=8.5)
ax[0].set_ylabel("活跃区 RMSE（无量纲）")
ax[0].set_title("换输出空间：乘性残差略胜出（+6%）", fontsize=12)
ax[0].grid(axis="y", alpha=0.25)

ax[1].scatter(err_b1, err_mu, s=26, c="#d62728", alpha=0.8, edgecolor="none")
lim = max(err_b1.max(), err_mu.max()) * 1.08
ax[1].plot([0, lim], [0, lim], "k--", lw=1)
ax[1].set_xlabel("全局单系数 B1 的活跃区 RMSE")
ax[1].set_ylabel("乘性残差 NN 的活跃区 RMSE")
ax[1].set_title(f"逐断面对比：{int(np.sum(err_mu < err_b1))}/45 条被乘性残差改善", fontsize=12)
ax[1].grid(alpha=0.25)
ax[1].set_xlim(0, lim); ax[1].set_ylim(0, lim)
ax[1].text(0.04, 0.92, "对角线以下 = 比基线好", transform=ax[1].transAxes, fontsize=8.5)

fig.tight_layout()
fig.savefig(FIG, dpi=180)
print("->", FIG)
