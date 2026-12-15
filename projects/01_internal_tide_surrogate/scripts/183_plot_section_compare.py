# -*- coding: utf-8 -*-
"""183_plot_section_compare.py —— 三条断面地形/坡度对比，解释为什么 116°E 不出内潮。"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
for c in ["/System/Library/Fonts/Supplemental/Arial Unicode.ttf"]:
    if os.path.exists(c): font_manager.fontManager.addfont(c)
plt.rcParams["font.family"] = ["Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

cases = [("tja1", "TJA1（旧，250 km，max 坡度 7.8%）", "#2b6ea8"),
         ("msacs", "116°E（穿 Buoy1，178 km，max 2.0%）", "#c25b56"),
         ("msacs2", "135°（穿 Buoy1，251 km，max 8.3%）", "#2f8f4e")]
fig, ax = plt.subplots(2, 1, figsize=(9, 7), sharex=False)
for case, lab, col in cases:
    f = os.path.join(PROJ, "data", "ml", "schism_2dv_%s.npz" % case)
    if not os.path.exists(f):
        print("缺", f); continue
    d = np.load(f); x, H = d["x_km"], d["H"]
    slp = np.abs(np.gradient(H, x * 1000)) * 100
    ax[0].plot(x, H, lw=1.8, color=col, label=lab)
    ax[1].plot(x, slp, lw=1.6, color=col, label=lab)
ax[0].set_ylabel("水深 (m)"); ax[0].invert_yaxis(); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
ax[0].set_title("(a) 三条断面的地形剖面", fontsize=10)
ax[1].axhline(4.0, ls="--", lw=1, color="gray")
ax[1].text(5, 4.2, "4%（内潮生成活跃的参考线）", fontsize=8, color="gray")
ax[1].set_xlabel("x (km)"); ax[1].set_ylabel("|dH/dx| (%)"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
ax[1].set_title("(b) 坡度对比：116°E 全线低于 2%，另两条有 7–8% 的陡坡段", fontsize=10)
plt.tight_layout()
out = os.path.join(PROJ, "results", "section_compare_slope.png")
plt.savefig(out, dpi=150, bbox_inches="tight"); print("已写", out)
