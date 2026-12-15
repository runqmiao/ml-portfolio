#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""05_plot_diag.py —— 诊断三联图（v2：排序 + 无图例遮挡 + 标题分层）"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASE = os.path.join(BASE, "schism_2dv")
d = np.load(os.path.join(CASE, "诊断_收敛性.npz"))

INK, MUTED, GRID = "#1b2733", "#6b7c8c", "#e2e8ee"
BLUE, ORANGE, TEAL, RED = "#2f6f9f", "#d97706", "#0f8b7a", "#b93a32"

s = d["s"]; order = np.argsort(s); ss = s[order]
dep = d["dep"][order]
u_surf = d["u_surf_prof"][order]
u_bot = d["u_bot_prof"][order]
eta_last = d["eta_last"][order]
s_tj = float(s[int(d["idx_tj"])])

fig = plt.figure(figsize=(15.4, 11.0), dpi=200, facecolor="white")
gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.22,
                      left=0.065, right=0.965, top=0.855, bottom=0.175)

fig.text(0.065, 0.965, "SCHISM 2DV 内潮算例 · 跑完之后的体检", fontsize=21, fontweight="bold", color=INK)
fig.text(0.065, 0.925,
         "15 天 / 432,000 步 / 360 帧完整落盘 / 无 NaN —— 三个硬指标说明这一版不能当「真值」用",
         fontsize=11.2, color=MUTED)

# ---- ① 流速 ----
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(d["t"], d["us_max"], lw=1.8, color=BLUE)
ax1.plot(d["t"], d["ub_max"], lw=1.3, color=TEAL)
imax = int(np.argmax(d["us_max"]))
ax1.plot(d["t"][imax], d["us_max"][imax], "v", ms=8, color=RED)
ax1.annotate("峰 %.2f m/s @ %.1f 天" % (d["us_max"][imax], d["t"][imax]),
             xy=(d["t"][imax], d["us_max"][imax]), xytext=(d["t"][imax] - 6.6, 2.02),
             fontsize=10, color=RED, arrowprops=dict(arrowstyle="->", color=RED, lw=1.2))
ax1.axhline(0.3, color=MUTED, ls=":", lw=1.1)
ax1.text(0.15, 0.40, "量级参考：南海北部陆坡内潮表层 ≈ 0.1–0.3 m/s", fontsize=8.6, color=MUTED)
ax1.text(0.12, 2.40, "表层最大 |u|", fontsize=9.5, color=BLUE)
ax1.text(7.6, 0.10, "底层最大 |u|（≈0）", fontsize=9.5, color=TEAL)
ax1.set_xlabel("模式时间（天）", fontsize=10); ax1.set_ylabel("|u| (m/s)", fontsize=10)
ax1.set_ylim(0, 2.65); ax1.set_xlim(0, 15.2)
ax1.grid(alpha=0.25, color=GRID); ax1.set_axisbelow(True)
ax1.set_title("① 流速不收敛：前 2 天均值 1.15 → 末 2 天 1.50 m/s", fontsize=11.5,
              color=INK, loc="left", pad=8)

# ---- ② 水位 ----
ax2 = fig.add_subplot(gs[0, 1])
ax2.fill_between(d["t"], d["e_min"], d["e_max"], color="#f6e0c8", alpha=0.55)
ax2.plot(d["t"], d["e_mean"], lw=1.8, color=ORANGE)
ax2.axhline(0.243, color=RED, ls="--", lw=1.0)
ax2.text(15.0, 0.30, "M2 强迫振幅 0.243 m", fontsize=8.8, color=RED, ha="right",
         bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
ax2.text(0.35, 0.44, "全域 min–max 包络", fontsize=9.5, color="#a8722f")
ax2.text(0.35, -0.50, "全域平均水位", fontsize=9.5, color=ORANGE)
ax2.set_xlabel("模式时间（天）", fontsize=10); ax2.set_ylabel("水位 (m)", fontsize=10)
ax2.grid(alpha=0.25, color=GRID); ax2.set_axisbelow(True)
ax2.set_title("② 整个断面一起升降 ±0.5 m，而不是潮波在传播", fontsize=11.5,
              color=INK, loc="left", pad=8)
ax2.text(0.02, 0.97, "TJ-A1 点末 5 天水位振幅 1.07 m ≈ 强迫的 4.4 倍",
         transform=ax2.transAxes, fontsize=9, color=RED, fontweight="bold", va="top")

# ---- ③ 沿断面流速 ----
ax3 = fig.add_subplot(gs[1, 0])
ax3.plot(ss, u_surf, lw=1.6, color=BLUE)
ax3.plot(ss, u_bot, lw=1.2, color=TEAL)
ax3.axvline(s_tj, color=RED, ls=":", lw=1.4)
ax3.text(s_tj + 5, 0.66, "TJ-A1\nH≈2003 m", fontsize=9, color=RED)
ax3.text(8, 0.60, "末帧表层 |u|", fontsize=9.5, color=BLUE)
ax3.text(8, 0.07, "末帧底层 |u|", fontsize=9.5, color=TEAL)
ax3.text(0.5, 0.735, "两端 u≈0（边界强制）", fontsize=8.6, color=RED)
ax3.set_xlabel("沿断面距离 (km)", fontsize=10); ax3.set_ylabel("|u| (m/s)", fontsize=10)
ax3.set_ylim(-0.02, 0.80); ax3.set_xlim(-3, 253)
ax3.grid(alpha=0.25, color=GRID); ax3.set_axisbelow(True)
ax3.set_title("③ 高流速集中在 240 km 浅水端，TJ-A1 站位反而偏弱", fontsize=11.5,
              color=INK, loc="left", pad=8)

# ---- ④ 地形 ----
ax4 = fig.add_subplot(gs[1, 1])
ax4.plot(ss, -dep, lw=1.5, color=MUTED)
ax4.set_ylabel("水深 (m)", fontsize=10); ax4.set_xlabel("沿断面距离 (km)", fontsize=10)
ax4.set_ylim(-3300, 260)
ax4.grid(alpha=0.25, color=GRID); ax4.set_axisbelow(True)
ax4.text(60, -1900, "断面水深", fontsize=9.5, color=MUTED)
ax4.text(35, -700, "末帧水位（近乎水平）\n橙虚线为 ×300 放大示意", fontsize=9, color=ORANGE)
ax4.set_title("④ 地形与强迫：两端 555 / 3149 m，跨 250 km", fontsize=11.5,
              color=INK, loc="left", pad=8)
ax4.axhline(0, color=GRID, lw=0.8)
ax4.plot(ss, eta_last * 300, lw=1.2, color=ORANGE, ls="--")
ax4.text(0.02, 0.10, "水位沿断面几乎水平 → 没有坡度驱动的流动\n（橙虚线为水位 ×300 放大示意）",
         transform=ax4.transAxes, fontsize=8.8, color=ORANGE, fontweight="bold")

fig.text(0.065, 0.088,
         "判读：bctides.in 用 ibtype=3（水位与流速同时强制）且 u_amp=0 —— 两端流速被钉死为 0；"
         "水位强迫只能让整段水体一起升降，能量在断面内往复反射并逐日累积。",
         fontsize=10.2, color=RED)
fig.text(0.065, 0.053,
         "修法：改成 ibtype=0（只给水位、流速由模式自解），或保留 ibtype=3 但按长波关系给 "
         "u_amp≈η√(g/H)、相位差 90°。改完需重跑约 9 小时。",
         fontsize=10.2, color=INK)
fig.text(0.065, 0.020,
         "数据：schism_2dv/outputs/schout_000000_1..360.nc；脚本 scripts/04_diagnose_run.py、05_plot_diag.py",
         fontsize=8.6, color=MUTED)

out = os.path.join(CASE, "诊断_算例收敛性.png")
fig.savefig(out, dpi=200, facecolor="white")
print("已输出：", out)
