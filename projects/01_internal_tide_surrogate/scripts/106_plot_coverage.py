# -*- coding: utf-8 -*-
"""106_plot_coverage.py —— 28 条断面的几何覆盖度与第二批选型依据。

左图：长度 L × 浅端水深 Hmin 的散点，标出已跑的 4 条、第二批 4 条、其余 20 条；
右图：8 条选中断面的水深剖面（按自身长度归一化后叠画），看几何多样性。
输出：results/section_coverage.png/.pdf
"""
import glob
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
NEW = os.path.dirname(PROJ)
R = os.path.join(PROJ, "results")

DONE = {"R06", "JMNW3", "R05", "NW8"}
BATCH2 = {"R02", "R01", "R08", "L13"}
BATCH3 = {"R03", "R07", "L8", "L9"}


def read_sec(path):
    """断面文件有逗号/空格两种写法，自动判别。"""
    for delim in (",", None):
        try:
            d = np.loadtxt(path, delimiter=delim, ndmin=2)
            if d.shape[1] >= 3:
                return d
        except ValueError:
            pass
    return None


def geo(d):
    lon, lat, dep = d[:, 0], d[:, 1], -d[:, 2]
    dx = (np.diff(lon) * 111.32 * np.cos(np.deg2rad(lat[:-1]))) ** 2 + (np.diff(lat) * 110.57) ** 2
    return float(np.nansum(np.sqrt(dx))), dep


secs = {}
for f in sorted(glob.glob(os.path.join(NEW, "data", "R", "*.txt"))) + \
         sorted(glob.glob(os.path.join(NEW, "data", "MRQ", "*.txt"))):
    base = os.path.basename(f)
    key = base.replace("_comma", "").replace(".txt", "")
    if key.startswith("R_"):
        tail = key[2:]
        key = ("R" + tail) if tail.isdigit() else tail   # R_08→R08；R_NW8→NW8
    if key in secs and "_comma" not in base:
        continue                            # 优先保留有逗号版本的量测（同一条）
    d = read_sec(f)
    if d is None:
        continue
    L, dep = geo(d)
    secs[key] = dict(L=L, hmin=float(np.nanmin(dep)), hmax=float(np.nanmax(dep)), dep=dep, file=f)


fig = plt.figure(figsize=(12.2, 4.9))
gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.24)

# --- 左：覆盖度散点 ---
ax = fig.add_subplot(gs[0, 0])
for key, v in secs.items():
    if key in DONE:
        ax.scatter(v["L"], v["hmin"], s=95, marker="o", c="#2f6db3", zorder=5, edgecolor="k", lw=0.6)
        ax.annotate(key, (v["L"], v["hmin"]), fontsize=7.5, xytext=(5, 5), textcoords="offset points", color="#1b4a80")
    elif key in BATCH3:
        ax.scatter(v["L"], v["hmin"], s=120, marker="^", c="#7b3fa0", zorder=6, edgecolor="k", lw=0.5)
        ax.annotate(key, (v["L"], v["hmin"]), fontsize=7.5, xytext=(5, 4), textcoords="offset points",
                    color="#5b2b78")
    elif key in BATCH2:
        ax.scatter(v["L"], v["hmin"], s=150, marker="*", c="#c0392b", zorder=6, edgecolor="k", lw=0.5)
        ax.annotate(key, (v["L"], v["hmin"]), fontsize=8, xytext=(6, -3), textcoords="offset points",
                    color="#8e2b20", fontweight="bold")
    else:
        ax.scatter(v["L"], v["hmin"], s=26, marker="o", c="#bbbbbb", zorder=2)
ax.set_xlabel("断面长度 / km")
ax.set_xlim(150, 1060)
ax.set_ylabel("浅端水深 $H_{min}$ / m（对数）")
ax.set_yscale("log")
ax.set_title("28 条断面在（长度, 浅端水深）平面上的分布", fontsize=10.5)
ax.grid(alpha=0.25)
ax.scatter([], [], s=95, marker="o", c="#2f6db3", edgecolor="k", lw=0.6, label="第一批（4 条，已完成）")
ax.scatter([], [], s=150, marker="*", c="#c0392b", edgecolor="k", lw=0.5, label="第二批（4 条，已完成）")
ax.scatter([], [], s=120, marker="^", c="#7b3fa0", edgecolor="k", lw=0.5, label="第三批（4 条，已完成）")
ax.scatter([], [], s=26, marker="o", c="#bbbbbb", label="其余（16 条）")
ax.legend(fontsize=8, loc="upper left")

# --- 右：8 条选中断面剖面 ---
ax2 = fig.add_subplot(gs[0, 1])
cmap = plt.get_cmap("tab10")
order = ["NW8", "L8", "R08", "L9", "R05", "JMNW3", "L13", "R06", "R03", "R07", "R01", "R02"]
for k, key in enumerate(order):
    v = secs[key]
    dep = v["dep"]
    xn = np.linspace(0, 1, len(dep))
    ls = "-." if key in BATCH3 else "-"
    lw = 1.9 if key in (BATCH2, BATCH3) else 1.5
    ax2.plot(xn, -dep, ls, lw=lw, color=cmap(k % 10),
             label="%s（%.0f km, %.0f–%.0f m）" % (key, v["L"], v["hmin"], v["hmax"]))
ax2.set_xlabel("相对位置（0=起点，1=终点）")
ax2.set_ylabel("水深 / m")
ax2.set_ylim(-4300, 0)
ax2.grid(alpha=0.25)
ax2.legend(fontsize=6.6, ncol=2, loc="lower left")
ax2.set_title("12 条选中断面的水深剖面（实线=已完成 8 条，点划=第三批 4 条）", fontsize=10)

fig.suptitle("断面几何覆盖度：12/28 已完成", fontsize=12)
fig.savefig(os.path.join(R, "section_coverage.png"), dpi=160, bbox_inches="tight")
fig.savefig(os.path.join(R, "section_coverage.pdf"), bbox_inches="tight")
print("saved；共 %d 条断裂面" % len(secs))
for key in order:
    v = secs[key]
    print("%-10s L=%6.1f  H=%5.0f-%5.0f" % (key, v["L"], v["hmin"], v["hmax"]))
