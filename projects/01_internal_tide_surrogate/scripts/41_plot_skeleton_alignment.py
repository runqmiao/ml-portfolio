#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""图5：骨架垂向结构对齐 + 沿程正压幅值（Q 口径）"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Songti SC", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "synthetic", "physics")
FIG = "/Users/miaorunqiao/mrq/mrqq/机器学习/两项目总结_2026-11/图5_骨架结构对齐.png"

se = np.load(os.path.join(OUT, "schism_tj_profile.npz"))      # sbt, schism(常数N²前的旧对比), celt
# 旧对比文件里的 celt 是"常数 N²"那版；统一层结那版在 q_skeleton_schism_n2.npz
new = np.load(os.path.join(OUT, "q_skeleton_schism_n2.npz"))   # sbt, schism, celt_n2
sbt, sch = new["sbt"], new["schism"]
c_old = np.interp(sbt, se["sbt"], se["celt"])
c_new = new["celt_n2"]

ub = np.load(os.path.join(OUT, "schism_ubt_envelope.npz"))
qp = np.load(os.path.join(OUT, "q_profile_forcing.npz"))

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1, 1.25]})

# 左：垂向结构
ax[0].plot(sch * 100, sbt, "k-", lw=2.2, label="SCHISM 2DV（M2 斜压）")
ax[0].plot(c_new * 100, sbt, "o-", color="#d62728", ms=3, lw=1.8,
           label="CELT-Q（统一层结，表/底 3.53）")
ax[0].plot(c_old * 100, sbt, "-", color="#4a6fa5", lw=1.4, alpha=0.85,
           label="CELT-Q（常数 N²，表/底 0.21）")
ax[0].set_xlabel("M2 斜压流速振幅 (cm/s)")
ax[0].set_ylabel("离底高度分数（0=底，1=表）")
ax[0].set_title("TJ-A1：表/底比值对上了，内部节点还没对上", fontsize=12)
ax[0].legend(fontsize=8.5, loc="upper left")
ax[0].grid(alpha=0.25)
ax[0].annotate("表/底：3.44 → 3.53", xy=(0.42, 0.06), xycoords="axes fraction",
               fontsize=9, color="#d62728")
ax[0].annotate("SCHISM 是单瓣低模态；\nCELT-Q 仍是多瓣（mode-1 仅 11%、峰值第 3 阶）",
               xy=(0.30, 0.72), xycoords="axes fraction", fontsize=8.5, color="#333")

# 右：沿程正压幅值 vs Q 口径
ax[1].plot(ub["xm"], ub["amp_ubt"] * 100, "-", color="#2ca02c", lw=1.8,
           label="SCHISM 沿程 M2 正压流速幅值")
ax[1].axhline(0.71, ls="--", color="#888", lw=1.2, label="原标量口径（边界 0.71 cm/s）")
ax[1].axvline(151.8, ls=":", color="#d62728", lw=1.2)
ax[1].annotate("TJ 151.8 km：2.56 cm/s\n≈ 边界值的 3.6 倍", xy=(120, 5.2), fontsize=8.5, color="#d62728")
ax[1].annotate("深端腹点 7.16 cm/s", xy=(200, 6.2), fontsize=8.5, color="#2ca02c")
ax[1].set_xlabel("距断面起点 (km)")
ax[1].set_ylabel("M2 正压流速幅值 (cm/s)")
ax[1].set_title("量级差的来源：把边界值当成了当地值", fontsize=12)
ax[1].legend(fontsize=8.5, loc="upper left")
ax[1].grid(alpha=0.25)

fig.tight_layout()
fig.savefig(FIG, dpi=180)
print("->", FIG)
