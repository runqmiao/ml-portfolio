# -*- coding: utf-8 -*-
"""103_plot_generalization.py —— 跨断面泛化的分层对比柱图。

每个测试断面四根柱：零样本（仅 R06 族训练）/ 留一断面 / 目标断面微调 / 同分布，
外加虚线为该断面的双线性基线。
用法：103_plot_generalization.py
"""
import os, json, numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
rcParams["axes.unicode_minus"] = False
HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
R = os.path.join(PROJ, "results")

GROUPS = [("nw8", "schism_2dv_nw8", "NW8\n199 km，684–3455 m", "looe_nw8", 51),
          ("r05", "schism_2dv_r05", "R05\n372 km，68–2900 m", "looe_r05", 51),
          ("jmnw3", "schism_2dv_jmnw3", "JMNW3\n437 km，106–3862 m", "looe_jmnw3", 51)]
SER = ["zs", "LOO", "FT", "all"]
LAB = {"zs": "零样本（仅 R06 族）", "LOO": "留一断面", "FT": "目标断面微调（51 帧）",
       "all": "同分布（6 条联合训练）"}
COL = {"zs": "#c0392b", "LOO": "#e67e22", "FT": "#16a085", "all": "#2e86c1"}


def get(tag, case, key):
    f = os.path.join(R, "metrics_%s.json" % tag)
    if not os.path.exists(f):
        return np.nan
    j = json.load(open(f))
    pc = j.get("per_case", {}).get(case)
    if pc is not None:
        return 100 * pc.get(key, np.nan)
    return np.nan


fig, ax = plt.subplots(figsize=(8.4, 4.2))
x = np.arange(len(GROUPS)); w = 0.2
for i, (key, case, lab, ltag, nf) in enumerate(GROUPS):
    tags = {"zs": "zse", "LOO": ltag, "FT": "fte_%s_%d" % (key, nf), "all": "all6_emb"}
    for k, s in enumerate(SER):
        v = get(tags[s], case, "relL2")
        if np.isnan(v):
            continue
        p = x[i] + (k - 1.5) * w
        ax.bar(p, v, w * 0.92, color=COL[s], label=LAB[s] if i == 0 else None)
        ax.text(p, v + 0.25, "%.1f" % v, ha="center", va="bottom", fontsize=7.6)
    b = get("zse", case, "relL2_base")
    if not np.isnan(b):
        ax.hlines(b, x[i] - 1.9 * w, x[i] + 1.9 * w, color="0.25", ls="--", lw=1.1)
        ax.text(x[i] - 1.85 * w, b - 0.4, "双线性基线 %.1f%%" % b, fontsize=7.2, ha="left", va="top")

ax.set_xticks(x); ax.set_xticklabels([g[2] for g in GROUPS], fontsize=8.6)
ax.set_ylabel("相对 L2 / %", fontsize=10)
ax.set_title("跨断面泛化：不同训练集合下的相对 L2（各断面后 35% 时段为测试集，交界留 0.5 d）", fontsize=10)
ax.legend(fontsize=7.6, loc="upper right", ncol=1, framealpha=0.95)
ax.grid(axis="y", alpha=0.25)
ax.set_ylim(0, 24.5)
fig.tight_layout()
fig.savefig(os.path.join(R, "generalization.png"), dpi=170, bbox_inches="tight")
fig.savefig(os.path.join(R, "generalization.pdf"), bbox_inches="tight")
print("→ results/generalization.png")
for key, case, lab, ltag, nf in GROUPS:
    print("%-6s 基线 %5.1f%% 零样本 %5.1f%% 留一 %5.1f%% 微调 %5.1f%% 同分布 %5.1f%%"
          % (key, get("zse", case, "relL2_base"), get("zse", case, "relL2"),
             get(ltag, case, "relL2"), get("fte_%s_%d" % (key, nf), case, "relL2"),
             get("all6_emb", case, "relL2")))
