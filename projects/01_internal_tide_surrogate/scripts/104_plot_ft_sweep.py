# -*- coding: utf-8 -*-
"""104_plot_ft_sweep.py —— 跨断面微调数据量扫描曲线。

横轴：目标断面用于微调的帧数（每帧 1.2 h）；纵轴：相对 L2。
虚线给出该断面的双线性基线、零样本、留一水平，右端标出全量联合训练水平。
用法：104_plot_ft_sweep.py
"""
import os, json, numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
rcParams["axes.unicode_minus"] = False
HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
R = os.path.join(PROJ, "results")

NS = [10, 20, 40, 51]
SPEC = [("nw8", "NW8（199 km，无陆架）", "#8e44ad"),
        ("r05", "R05（372 km，浅深端）", "#27ae60"),
        ("jmnw3", "JMNW3（437 km，同类型）", "#2e86c1")]

fig, ax = plt.subplots(figsize=(7.4, 4.2))
for key, lab, col in SPEC:
    z = json.load(open(os.path.join(R, "metrics_zse.json")))["per_case"]["schism_2dv_" + key]
    l = json.load(open(os.path.join(R, "metrics_looe_%s.json" % key)))["per_case"]["schism_2dv_" + key]
    a = json.load(open(os.path.join(R, "metrics_all6_emb.json")))["per_case"]["schism_2dv_" + key]
    ys = []
    for n in NS:
        j = json.load(open(os.path.join(R, "metrics_fte_%s_%d.json" % (key, n))))
        ys.append(100 * j["relL2"])
    ax.plot(NS, ys, "o-", color=col, lw=1.8, ms=5, label=lab)
    ax.axhline(100 * z["relL2"], color=col, ls=":", lw=1.0, alpha=0.85)
    ax.axhline(100 * a["relL2"], color=col, ls="--", lw=1.0, alpha=0.55)
    ax.text(53.5, 100 * z["relL2"], "零样本 %.1f" % (100 * z["relL2"]), fontsize=6.8,
            color=col, va="center")
    ax.text(53.5, 100 * a["relL2"], "全量 %.1f" % (100 * a["relL2"]), fontsize=6.8,
            color=col, va="center", alpha=0.75)
    ax.annotate("%.1f" % ys[0], (NS[0], ys[0]), textcoords="offset points", xytext=(-4, 7),
                fontsize=7, color=col)
    ax.annotate("%.1f" % ys[-1], (NS[-1], ys[-1]), textcoords="offset points", xytext=(-10, -12),
                fontsize=7, color=col)

ax.set_xticks(NS)
ax.set_xticklabels(["%d\n(%.1f d)" % (n, n * 0.05) for n in NS], fontsize=8.5)
ax.set_xlabel("目标断面微调帧数", fontsize=10)
ax.set_ylabel("相对 L2 / %", fontsize=10)
ax.set_xlim(4, 68)
ax.set_title("跨断面微调：0.5 天（10 帧）算例即把误差压到基线一半左右", fontsize=10)
ax.legend(fontsize=8, loc="upper right")
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(R, "ft_sweep.png"), dpi=170, bbox_inches="tight")
fig.savefig(os.path.join(R, "ft_sweep.pdf"), bbox_inches="tight")
print("→ results/ft_sweep.png")
for key, lab, _ in SPEC:
    z = json.load(open(os.path.join(R, "metrics_zse.json")))["per_case"]["schism_2dv_" + key]
    print("%-6s 基线 %.1f%% 零样本 %.1f%% → 10 帧 %.1f%%"
          % (key, 100 * z["relL2_base"], 100 * z["relL2"],
             100 * json.load(open(os.path.join(R, "metrics_fte_%s_10.json" % key)))["relL2"]))
