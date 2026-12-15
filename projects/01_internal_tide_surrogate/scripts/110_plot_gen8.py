# -*- coding: utf-8 -*-
"""110_plot_gen8.py —— 7 条断面 × 5 种训练集合的跨断面泛化图。

读 results/gen8_table.json（由本轮流水线汇总）。柱状图按断面分组，
纵轴为相对 L2（越低越好），每根柱子对应一种训练集合。
输出：results/generalization8.png/.pdf
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
R = os.path.join(PROJ, "results")

rows = json.load(open(os.path.join(R, "gen8_table.json")))
order = ["nw8", "r05", "jmnw3", "r02", "r01", "r08", "l13"]
keys = [("base", "双线性基线", "#9aa5b1"),
        ("zs", "零样本（仅 R06 族）", "#5b8ff9"),
        ("loo", "留一（其余 9 条）", "#5ad8a6"),
        ("ft", "微调 51 帧", "#f6bd16"),
        ("all", "同分布（10 条联合）", "#e8684a")]

fig, ax = plt.subplots(figsize=(11.0, 4.6))
n = len(order)
w = 0.16
x = np.arange(n)
for k, (key, lab, col) in enumerate(keys):
    v = [rows[s][key] for s in order]
    ax.bar(x + (k - 2) * w, v, w, label=lab, color=col, edgecolor="k", lw=0.4)
    for xi, vi in zip(x + (k - 2) * w, v):
        ax.text(xi, vi + 0.35, "%.1f" % vi, ha="center", va="bottom", fontsize=6.2, rotation=90)

ax.set_xticks(x)
ax.set_xticklabels(["%s\n%s" % (s, {"nw8": "199 km 无陆架", "r05": "372 km 浅深端",
                                    "jmnw3": "436 km 同类型", "r02": "1003 km 最长",
                                    "r01": "944 km 全深海", "r08": "335 km 最浅陆架",
                                    "l13": "521 km 落差最大"}[s]) for s in order], fontsize=8)
ax.set_ylabel("相对 L2 / % （越低越好）")
ax.set_ylim(0, 36)
ax.grid(axis="y", alpha=0.25)
ax.legend(fontsize=8, ncol=5, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.13))
ax.set_title("跨断面泛化（7 条未见断面，embargo 0.5 d，身份通道=潮族）", fontsize=11, pad=28)
fig.tight_layout()
fig.savefig(os.path.join(R, "generalization8.png"), dpi=160, bbox_inches="tight")
fig.savefig(os.path.join(R, "generalization8.pdf"), bbox_inches="tight")
print("已写 results/generalization8.png")
