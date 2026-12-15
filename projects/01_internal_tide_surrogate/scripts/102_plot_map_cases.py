# -*- coding: utf-8 -*-
"""102_plot_map_cases.py —— 四个算例断面在南海北部的实际位置。

输出 results/sections_map_cases.png / .pdf
"""
import os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LightSource

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
NEW = os.path.dirname(PROJ)
R = os.path.join(PROJ, "results")

CASES = [("R06_comma.txt", "R06 主算例\n543 km，94–3823 m", "#c0392b", (-52, 16)),
         ("R_JMNW3_comma.txt", "JMNW3\n437 km，106–3862 m", "#2e86c1", (0, 10)),
         ("R05_comma.txt", "R05\n372 km，68–2900 m", "#27ae60", (46, -26)),
         ("R_NW8_comma.txt", "NW8\n199 km，684–3455 m", "#8e44ad", (0, 10))]

b = np.load(os.path.join(PROJ, "data", "real", "scs_public", "bathy_scs_005.npz"))
LON, LAT, H = b["lon"], b["lat"], b["H"]
Z = np.where(H > 0, np.nan, H)

fig, ax = plt.subplots(figsize=(8.6, 7.4))
im = ax.pcolormesh(LON, LAT, Z, cmap=plt.cm.gist_earth, vmin=-6500, vmax=0, shading="auto", rasterized=True)
cb = fig.colorbar(im, ax=ax, shrink=0.72, pad=0.02); cb.set_label("水深 / m", fontsize=10)
ax.contour(LON, LAT, Z, levels=[-3000, -2000, -1000, -500], colors="k", linewidths=0.3, alpha=0.4)
ax.contourf(LON, LAT, (H > 0).astype(float), levels=[0.5, 1.5], colors=["#eae4d3"], zorder=1)

handles = []
for fn, lab, col, off in CASES:
    d = np.loadtxt(os.path.join(NEW, "data", "R", fn), delimiter=",")
    ax.plot(d[:, 0], d[:, 1], color=col, lw=2.6, solid_capstyle="round", zorder=5)
    ax.plot(d[0, 0], d[0, 1], "o", color=col, ms=5, zorder=6)
    ax.plot(d[-1, 0], d[-1, 1], "s", color=col, ms=5, zorder=6)
    ax.annotate(lab, (d[len(d) // 2, 0], d[len(d) // 2, 1]), textcoords="offset points",
                xytext=off, fontsize=7.5, color=col, ha="center", zorder=7,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.72))
    handles.append(Line2D([], [], color=col, lw=2.6, label=lab.split("\n")[0] + "（" + lab.split("\n")[1] + "）"))

ax.set_xlim(109, 123); ax.set_ylim(15.5, 23.5)
ax.set_xlabel("经度 / °E", fontsize=11); ax.set_ylabel("纬度 / °N", fontsize=11)
ax.set_title("多断面泛化：四个算例断面的位置", fontsize=13)
ax.grid(alpha=0.25, ls=":")
ax.legend(handles=handles, loc="lower left", fontsize=8.2, framealpha=0.92)

fig.tight_layout()
fig.savefig(os.path.join(R, "sections_map_cases.png"), dpi=170, bbox_inches="tight")
fig.savefig(os.path.join(R, "sections_map_cases.pdf"), bbox_inches="tight")
print("→ results/sections_map_cases.png")
