#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
63_plot_truth_cases.py
真值算例三档对比：
  (a) 近底 M4/M2 沿程
  (b) TJ 处 M2 斜压振幅的垂向剖面（附观测带）
  (c) 水面 M2 包络
  (d) TJ 处 M2/M4 柱状
用法：~/anaconda3/envs/ML/bin/python scripts/63_plot_truth_cases.py
"""
import os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Songti SC", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
FIG = os.path.normpath(os.path.join(PROJ, "..", "..", "..", "..", "机器学习", "两项目总结_2026-11"))
P = os.path.join(PROJ, "synthetic", "physics")
cases = [("harmonics_schism_2dv_truth.npz", "1.5×，旧 u_bc", "#c0392b"),
         ("harmonics_schism_2dv_truth_amp1.npz", "1.0×，旧 u_bc", "#2c7fb8"),
         ("harmonics_schism_2dv_truth_ubc.npz", "1.5×，u_bc 修正", "#27ae60")]
Ds = [(np.load(os.path.join(P, fn)), lab, col) for fn, lab, col in cases
      if os.path.exists(os.path.join(P, fn))]

fig, axes = plt.subplots(2, 2, figsize=(12.4, 9.0))
A0 = Ds[0][0]

ax = axes[0, 0]
ax.fill_between(A0["x_km"], 0, A0["H"], color="0.88")
ax2 = ax.twinx()
for d, lab, col in Ds:
    ax2.plot(d["x_km"], d["amp_u4"][:, 2], color=col, lw=1.4, label=lab)
ax2.set_ylabel("近底 M4 振幅 (m/s)"); ax.set_ylabel("水深 (m)"); ax.set_ylim(0, 3400)
ax2.legend(fontsize=9, frameon=False, loc="upper left")
ax.set_title("(a) 近底二倍频的绝对振幅沿程", fontsize=12, loc="left")

ax = axes[0, 1]
tj = 152
for d, lab, col in Ds:
    prof = d["amp_u2"][tj, :]
    z = np.linspace(-float(A0["H"][tj]), 0, len(prof))
    ax.plot(prof, z, color=col, lw=1.5, label=lab)
ax.axvspan(0.0122, 0.0163, color="#f39c12", alpha=0.25)
ax.text(0.021, -320, "ADCP 观测\n0.012–0.016", fontsize=9, color="#b9770e")
ax.set_xlabel("斜压 M2 振幅 (m/s)"); ax.set_ylabel("深度 (m)")
ax.legend(fontsize=9, frameon=False, loc="lower right")
ax.set_title("(b) TJ 垂向剖面：u_bc 修正后整体抬升", fontsize=12, loc="left")

ax = axes[1, 0]
for d, lab, col in Ds:
    ax.plot(d["x_km"], d["amp_e2"], color=col, lw=1.5, label=lab)
ax.axhline(0.3357, color="0.3", ls=":", lw=0.9, label="强迫振幅 0.336 m")
ax.set_ylabel("水面 M2 振幅 (m)"); ax.set_xlabel("沿断面距离 x (km)"); ax.set_ylim(0.25, 0.40)
ax.legend(fontsize=9, frameon=False)
ax.set_title("(c) 水位包络", fontsize=12, loc="left")

ax = axes[1, 1]
groups = ["近底 M2", "近底 M4", "表层 M2", "表层 M4"]
w = 0.26; xx = np.arange(4)
for j, (d, lab, col) in enumerate(Ds):
    vals = [d["amp_u2"][tj, 2], d["amp_u4"][tj, 2], d["amp_u2"][tj, -1], d["amp_u4"][tj, -1]]
    ax.bar(xx + (j - 1) * w, vals, width=w, color=col, label=lab)
ax.set_xticks(xx); ax.set_xticklabels(groups)
ax.set_ylabel("TJ 斜压振幅 (m/s)")
ax.legend(fontsize=9, frameon=False)
ax.set_title("(d) TJ 处四分量对比", fontsize=12, loc="left")

for ax in axes.ravel():
    ax.grid(alpha=0.22, lw=0.5)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
fig.tight_layout()
out = os.path.join(FIG, "图13_真值三档对比.png")
fig.savefig(out, dpi=170, bbox_inches="tight")
print("已保存:", out)
