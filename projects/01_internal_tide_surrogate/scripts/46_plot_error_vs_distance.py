#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""图7：误差 vs 距生成区距离（可用域分档）"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Songti SC", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MS = os.path.join(ROOT, "synthetic", "multisection")
FIG = "/Users/miaorunqiao/mrq/mrqq/机器学习/两项目总结_2026-11/图7_误差与距生成区距离.png"

m = json.load(open(os.path.join(MS, "error_vs_distance.json")))
rows = [r for r in m["bins"] if "e_B0" in r]
lo = np.array([r["lo"] for r in rows]); hi = np.array([r["hi"] for r in rows])
xc = 0.5 * (lo + hi)
nl = np.array([r["nl_mean"] for r in rows])
e0 = np.array([r["e_B0"] for r in rows])
e1 = np.array([r["e_B1"] for r in rows])
e2 = np.array([r["e_F2"] for r in rows])

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))

b = ax[0].bar(xc, nl * 1e3, width=(hi - lo) * 0.92, color="#bdbdbd", edgecolor="#777")
ax[0].set_xlabel("距生成区的相对距离 |s − s_gen| / L")
ax[0].set_ylabel("非线性残差平均幅度（10^-3，无量纲）")
ax[0].set_title("非线性只活在生成区附近（< 0.2L）", fontsize=12)
ax[0].axvspan(0, 0.2, color="#ffd9d9", alpha=0.45)
ax[0].text(0.10, nl.max() * 1e3 * 0.92, "有效域", ha="center", fontsize=9, color="#c0392b")
ax[0].grid(axis="y", alpha=0.25)

ax[1].plot(xc, e0 * 1e3, "o-", color="#999999", lw=1.6, label="B0 线性解（零修正）")
ax[1].plot(xc, e1 * 1e3, "s-", color="#4a6fa5", lw=1.6, label="B1 全局单系数")
ax[1].plot(xc, e2 * 1e3, "^-", color="#d62728", lw=1.8, label="F2 乘性残差 NN")
ax[1].axvspan(0, 0.2, color="#ffd9d9", alpha=0.45)
ax[1].set_xlabel("距生成区的相对距离 |s − s_gen| / L")
ax[1].set_ylabel("全场 RMSE（10^-3，无量纲）")
ax[1].set_title("超过 0.2L：线性已够用，NN 反而注入伪修正", fontsize=12)
ax[1].legend(fontsize=8.5, loc="upper left")
ax[1].grid(alpha=0.25)
ax[1].annotate("这里 NN 比 B0 差\n（把噪声当成信号）", xy=(0.55, 0.42), fontsize=8.5, color="#c0392b")

fig.tight_layout()
fig.savefig(FIG, dpi=180)
print("->", FIG)
