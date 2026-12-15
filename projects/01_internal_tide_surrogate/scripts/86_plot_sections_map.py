# -*- coding: utf-8 -*-
"""86_plot_sections_map.py —— 南海北部全部断面位置图（含 R06 热点标注）

输出：results/sections_map.png / .pdf
"""
import os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
NEW = os.path.dirname(PROJ)


def load_sec(path):
    try:
        d = np.loadtxt(path, delimiter=",")
    except Exception:
        d = np.loadtxt(path)
    if d.ndim != 2 or d.shape[1] < 3 or d.shape[0] < 50:
        return None
    return d[:, 0], d[:, 1], -d[:, 2]


secs = {}
for f in sorted(glob.glob(os.path.join(NEW, "data", "R", "*.txt"))) + \
         sorted(glob.glob(os.path.join(NEW, "data", "MRQ", "*.txt"))):
    r = load_sec(f)
    if r is None:
        continue
    lon, lat, h = r
    key = (round(lon[0], 1), round(lat[0], 1), round(lon[-1], 1), round(lat[-1], 1))
    key2 = (key[2], key[3], key[0], key[1])
    if key in secs or key2 in secs:
        continue
    grp = "MRQ" if "MRQ" in f else "R"
    secs[key] = (lon, lat, h, grp, os.path.basename(f))

b = np.load(os.path.join(PROJ, "data", "real", "scs_public", "bathy_scs_005.npz"))
LON, LAT, H = b["lon"], b["lat"], b["H"]

fig, ax = plt.subplots(figsize=(11, 9.5))
land = H > 0
Z = np.where(land, np.nan, H)
ls = LightSource(azdeg=315, altdeg=45)
cmap = plt.cm.gist_earth
im = ax.pcolormesh(LON, LAT, Z, cmap=cmap, vmin=-6500, vmax=0, shading="auto", rasterized=True)
cb = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.02)
cb.set_label("水深 (m)", fontsize=11)
ax.contour(LON, LAT, Z, levels=[-3000, -2000, -1000, -500], colors="k", linewidths=0.35, alpha=0.45)
ax.contourf(LON, LAT, land.astype(float), levels=[0.5, 1.5], colors=["#e8e2d0"], zorder=1)

for lon, lat, h, grp, name in secs.values():
    is_r06 = "R06" in name
    if is_r06:
        continue
    ax.plot(lon, lat, color="#1f5fa8" if grp == "R" else "#c0651a", lw=1.4, alpha=0.75, zorder=3)

# R06 高亮 + 热点段
lon6, lat6, h6, _, _ = secs[(115.1, 22.1, 120.1, 20.7)]
n = len(lon6); i260 = int(260 / 543.315 * (n - 1)); i300 = int(300 / 543.315 * (n - 1))
ax.plot(lon6, lat6, color="#c0392b", lw=3.2, zorder=5, label="R06（本研究断面，543 km）")
ax.plot(lon6[i260:i300], lat6[i260:i300], color="#8e44ad", lw=6, alpha=0.85, zorder=6,
        label="R06 非线性热点段 260–300 km")
ax.plot(lon6[0], lat6[0], "o", color="#c0392b", ms=6, zorder=7)
ax.plot(lon6[-1], lat6[-1], "s", color="#c0392b", ms=6, zorder=7)
ax.annotate("浅端 96 m", (lon6[0], lat6[0]), textcoords="offset points", xytext=(8, 6), fontsize=10, color="#c0392b")
ax.annotate("深端 3776 m", (lon6[-1], lat6[-1]), textcoords="offset points", xytext=(-8, -18), fontsize=10, color="#c0392b",
            ha="right")

ax.set_xlim(108, 124); ax.set_ylim(15, 24)
ax.set_xlabel("经度 (°E)", fontsize=12); ax.set_ylabel("纬度 (°N)", fontsize=12)
ax.set_title("南海北部断面分布：R 组 %d 条、MRQ 组 %d 条，共 %d 条"
             % (sum(1 for v in secs.values() if v[3] == "R"),
                sum(1 for v in secs.values() if v[3] == "MRQ"), len(secs)), fontsize=14)
ax.grid(alpha=0.25, ls=":")

from matplotlib.lines import Line2D
handles = [Line2D([], [], color="#1f5fa8", lw=1.6, label="R 组断面（%d 条）" % sum(1 for v in secs.values() if v[3] == "R")),
           Line2D([], [], color="#c0651a", lw=1.6, label="MRQ / L 组断面（%d 条）" % sum(1 for v in secs.values() if v[3] == "MRQ")),
           Line2D([], [], color="#c0392b", lw=3.2, label="R06（本研究断面，543 km）"),
           Line2D([], [], color="#8e44ad", lw=6, label="R06 热点段 260–300 km")]
ax.legend(handles=handles, loc="lower left", fontsize=10, framealpha=0.92)

# 经纬网格
ax.set_xticks(np.arange(108, 125, 2)); ax.set_yticks(np.arange(15, 25, 2))
plt.tight_layout()
for ext in ["png", "pdf"]:
    fig.savefig(os.path.join(PROJ, "results", "sections_map." + ext), dpi=170, bbox_inches="tight")
print("sections:", len(secs))
print("R06 端点:", lon6[0], lat6[0], "→", lon6[-1], lat6[-1])
print("热点段:", lon6[i260], lat6[i260], "→", lon6[i300], lat6[i300])
