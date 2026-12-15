# -*- coding: utf-8 -*-
"""P1 第 23 步：空间场的最终结论图（读 21 / 22 两个 CSV）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import DATA_PROC, FIG
from src.plotting import setup

setup()
import matplotlib.pyplot as plt

CASES = ["随机 5%", "连续 24h", "连续 72h", "连续 168h"]
d22 = pd.read_csv(DATA_PROC / "p1_空间场_单站对照.csv")
d21 = pd.read_csv(DATA_PROC / "p1_空间场消融.csv")

piv = d22.pivot(index="考卷", columns="方法", values="MAE_cm").reindex(CASES)

fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0), gridspec_kw={"width_ratios": [1.45, 1]})
x = np.arange(len(CASES)); w = 0.2
ax = axes[0]
seq = [("single_nh", "单站（无空间场）", "#c9d6df"),
       ("single_sp", "单站 + 空间场", "#7fa8c9"),
       ("noharm", "8 站（无空间场）", "#3a6f9c"),
       ("noharm_sp", "8 站 + 空间场", "#023047")]
for i, (k, lab, c) in enumerate(seq):
    b = ax.bar(x + (i - 1.5) * w, piv[k], w, label=lab, color=c)
    ax.bar_label(b, fmt="%.2f", fontsize=7.5, padding=1)
ax.set_xticks(x); ax.set_xticklabels(CASES)
ax.set_ylabel("MAE (cm)"); ax.set_ylim(0, piv.values.max() * 1.26)
ax.grid(axis="y", alpha=.22); ax.legend(fontsize=8.5, ncol=2, loc="upper left")
ax.set_title("① 有邻站时加空间场 = 无变化；没邻站时反而变差 20%", fontsize=10.5)

ax = axes[1]
sub = d21.pivot(index="考卷", columns="输入", values="MAE_cm").reindex(CASES)
base = sub["normal"]
for k, lab, c in (("zero", "空间通道置零", "#7fa8c9"), ("shift", "空间通道平移 5 天", "#c0504d")):
    ax.bar(x + (-0.16 if k == "zero" else 0.16), (sub[k] / base - 1) * 100, 0.32, label=lab, color=c)
ax.axhline(0, c="k", lw=.8)
ax.set_xticks(x); ax.set_xticklabels(CASES, fontsize=9)
ax.set_ylabel("相对正常输入的变化 (%)")
ax.grid(axis="y", alpha=.22); ax.legend(fontsize=8.5)
ax.set_title("② 模型确实在用（平移比置零更伤）", fontsize=10.5)

fig.suptitle("P1 第 19–22 步：空间场能提高可解释度，但没有提高补全精度", fontsize=13, y=.99)
fig.tight_layout()
out = FIG / "p1_空间场结论.png"
fig.savefig(out, dpi=165, bbox_inches="tight")
print("已保存", out)
print(piv.round(2).to_string())
print("\n消融：")
print(sub.round(2).to_string())