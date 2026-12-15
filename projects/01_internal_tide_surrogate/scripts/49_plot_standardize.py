#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""图8：A 项（按地形组标准化 + 扩样本稳定性）"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Songti SC", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MS = os.path.join(ROOT, "synthetic", "multisection")
FIG = "/Users/miaorunqiao/mrq/mrqq/机器学习/两项目总结_2026-11/图8_标准化与样本扩充.png"

g = json.load(open(os.path.join(MS, "group_standardize.json")))
e = json.load(open(os.path.join(MS, "expand_samples.json")))

modes = ["S0", "S1", "S2", "S3"]
labels = ["原样", "全局 z", "组内 z", "组内 z + 分组模型"]
x = np.arange(len(modes)); w = 0.36
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))

for j, (f, c) in enumerate([("F2", "#d62728"), ("F3", "#4a6fa5")]):
    rmse = [g[f"{f}_{m}"]["oof_act"] * 1e3 for m in modes]
    wins = [g[f"{f}_{m}"]["win"] for m in modes]
    b = ax[0].bar(x + (j - 0.5) * w, rmse, w, color=c, alpha=0.85,
                  label=f"{f}（胜面 {'/'.join(str(v) for v in wins)}）")
    for xi, v in zip(x + (j - 0.5) * w, rmse):
        ax[0].text(xi, v + 0.05, f"{v:.2f}", ha="center", fontsize=7.6)
ax[0].axhline(g["ref"]["B1"] * 1e3, color="#777", ls="--", lw=1.2, label=f"B1（{g['ref']['B1']*1e3:.2f}）")
ax[0].axhline(g["ref"]["oracle"] * 1e3, color="#2ca02c", ls=":", lw=1.2,
              label=f"oracle（{g['ref']['oracle']*1e3:.2f}）")
ax[0].set_xticks(x); ax[0].set_xticklabels(labels, fontsize=9)
ax[0].set_ylabel("活跃区 RMSE（千分之一，无量纲）")
ax[0].set_title("A1：组内标准化把 F2 的 R² 从 0.208 提到 0.400", fontsize=11.5)
ax[0].legend(fontsize=7.4, loc="upper center", ncol=2, framealpha=0.9)
ax[0].set_ylim(0, 9.2)
ax[0].grid(axis="y", alpha=0.25)

# 右：扩样本稳定性
pairs = [("F2", e["F2"]["win_vs_pooled"] / e["F2"]["n"] * 100, "#d62728"),
         ("F3", e["F3"]["win_vs_pooled"] / e["F3"]["n"] * 100, "#4a6fa5")]
bars = [p[1] for p in pairs]
ax[1].bar([0, 1], bars, 0.5, color=[p[2] for p in pairs], alpha=0.85)
ax[1].axhline(50, color="#777", ls="--", lw=1.2)
ax[1].text(0.5, 51.5, "50%：与单系数打平", fontsize=8, color="#777", ha="center")
for i, v in enumerate(bars):
    ax[1].text(i, v + 2, f"{v:.0f}%", ha="center", fontsize=10)
ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(["F2（基础+临界性）", "F3（再加相位）"], fontsize=9.5)
ax[1].set_ylabel("180 个样本（45 断面 × 4 批真值）上\n胜单系数的比例（%）", fontsize=9)
ax[1].set_ylim(0, 78)
ax[1].set_title("A2：换 4 批真值后，F2 仍过线、F3 始终不过线", fontsize=11.5)
ax[1].grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(FIG, dpi=180)
print("->", FIG)
