#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
20_plot_flather_fix.py
Flather 边界修好前后的对照：
A  max|hvel| 时间序列（ifltype=0 失控 / ifltype=3 / Flather 修复后）
B  域平均水位时间序列（质量泵动的直接指标）
C  最新帧的沿断面近底 |u| 剖面（ifltype=0 vs Flather）
D  沿断面表层 |u| 剖面

运行环境：~/anaconda3/envs/pyschism/bin/python
"""
import os
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASE = os.path.join(D, "schism_2dv")
RUNS = [("outputs_prev_ifl0", "ifltype=0（无辐射，质量泵动）", "#C0504D"),
        ("outputs_v1_ifltype3", "ifltype=3（仅水位，不收敛）", "#E0A458"),
        ("outputs", "Flather ifltype=4（修复后）", "#2E6DA4")]

plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.8,
                     "font.sans-serif": ["Heiti SC", "Songti SC", "DejaVu Sans"],
                     "axes.unicode_minus": False})

def scan(dirname, max_frames=None):
    import re
    fs = sorted(glob.glob(os.path.join(CASE, dirname, "schout_*.nc")),
                key=lambda p: int(re.findall(r"_(\d+)\.nc", p)[0]))
    if max_frames:
        fs = fs[:max_frames]
    import netCDF4
    t, hmax, emean = [], [], []
    for f in fs:
        try:
            ds = netCDF4.Dataset(f)
            t.append(float(np.ravel(ds["time"][:])[0]) / 86400)
            hmax.append(float(np.abs(ds["hvel"][:]).max()))
            emean.append(float(np.mean(ds["elev"][:])))
            ds.close()
        except Exception:
            continue
    return np.array(t), np.array(hmax), np.array(emean)

fig = plt.figure(figsize=(13, 9))
ax = fig.add_subplot(2, 2, 1)
ax2 = fig.add_subplot(2, 2, 2)
for dirname, label, c in RUNS:
    t, h, e = scan(dirname, 200)
    if t.size == 0:
        continue
    ax.plot(t, h, color=c, lw=1.5, label="%s（%d 帧）" % (label, t.size))
    ax2.plot(t, e, color=c, lw=1.5, label=label)
ax.set_xlabel("模式时间 (天)"); ax.set_ylabel("全域 max|u| (m/s)")
ax.set_yscale("log"); ax.set_title("A  流速峰值随时间", loc="left", fontweight="bold")
ax.legend(fontsize=8); ax.grid(alpha=0.25, which="both")
ax2.axhline(0, color="#999", lw=0.6)
ax2.set_xlabel("模式时间 (天)"); ax2.set_ylabel("域平均水位 (m)")
ax2.set_title("B  域平均水位（质量泵动指标）", loc="left", fontweight="bold")
ax2.legend(fontsize=8); ax2.grid(alpha=0.25)

# C/D 用最新可比帧
def load_frame(dirname, pick_last=True):
    import re
    fs = sorted(glob.glob(os.path.join(CASE, dirname, "schout_*.nc")),
                key=lambda p: int(re.findall(r"_(\d+)\.nc", p)[0]))
    import netCDF4
    for f in reversed(fs):
        try:
            ds = netCDF4.Dataset(f)
            hv = ds["hvel"][:].squeeze()          # (node, level, 2)
            ds.close()
            return hv
        except Exception:
            continue
    return None

for k, (title, lev_name) in enumerate([("C  表层 |u| 沿断面（level=-1）", -1), ("D  垂向切变 std(u) 沿断面（斜压强度）", "std")]):
    axx = fig.add_subplot(2, 2, 3 + k)
    for dirname, label, c in RUNS[::2]:
        hv = load_frame(dirname)
        if hv is None:
            continue
        prof = (hv[:, :, 0].std(axis=1) if lev_name == "std"
                else np.abs(hv[:, lev_name, 0]))
        axx.plot(np.arange(prof.size), prof, color=c, lw=1.3, label=label)
    axx.set_xlabel("节点序号（0 与末位=开边界）"); axx.set_ylabel("|u| (m/s)")
    axx.set_title(title, loc="left", fontweight="bold")
    axx.legend(fontsize=8); axx.grid(alpha=0.25)

fig.suptitle("SCHISM 2DV 内潮算例：把 Flather 边界修好之后", fontsize=13, fontweight="bold", x=0.01, ha="left")
fig.tight_layout(rect=[0, 0, 1, 0.95])
out = os.path.join(D, "schism_2dv", "诊断_Flather修复对照.png")
fig.savefig(out, dpi=200, bbox_inches="tight")
print("已保存:", out)
