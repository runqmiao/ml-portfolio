#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
62_plot_truth_diagnostics.py
画真值算例的沿程非线性诊断三联图：
  (a) 近底/表层 M4/M2 随 x（背景为水深）
  (b) 相位锁 cos(2φ2-φ4) 随 x，标注生成区
  (c) 水面 M2 振幅包络（无海绵 vs 有海绵）
用法：~/anaconda3/envs/ML/bin/python scripts/62_plot_truth_diagnostics.py
"""
import os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Songti SC", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
FIG = os.path.join(PROJ, "..", "..", "..", "..", "机器学习", "两项目总结_2026-11")
FIG = os.path.normpath(FIG)
os.makedirs(FIG, exist_ok=True)

A = np.load(os.path.join(PROJ, "synthetic/physics/harmonics_schism_2dv_truth.npz"))
B = np.load(os.path.join(PROJ, "synthetic/physics/harmonics_schism_2dv_truth_sponge.npz"))
x, H = A["x_km"], A["H"]

fig, axes = plt.subplots(3, 1, figsize=(9.6, 10.2), sharex=True)

ax = axes[0]
ax.fill_between(x, 0, H, color="0.85", label="水深")
ax2 = ax.twinx()
ax2.plot(x, A["amp_u4"][:, 2], color="#c0392b", lw=1.6, label="近底")
ax2.plot(x, A["amp_u4"][:, -1], color="#2c7fb8", lw=1.6, ls="--", label="表层")
ax2.set_ylabel("斜压 M4 振幅 (m/s)")
ax.set_ylabel("水深 (m)"); ax.set_ylim(0, 3400)
ax.axvspan(120, 150, color="#f39c12", alpha=0.18)
ax.text(135, 2500, "生成区", ha="center", color="#b9770e", fontsize=11)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9, frameon=False)
ax.set_title("(a) 二倍频的绝对振幅：峰值在脊顶与深端，脊区近底 0.028 m/s", fontsize=12, loc="left")

ax = axes[1]
def lock(a, k):
    c = np.cos(2 * a["pha_u2"][:, k] - a["pha_u4"][:, k]).copy()
    c[a["amp_u2"][:, k] < 0.01] = np.nan      # M2 太弱处相位无意义
    return c
ax.plot(x, lock(A, 2), color="#c0392b", lw=1.6, label="近底（无海绵）")
ax.plot(x, lock(A, -1), color="#2c7fb8", lw=1.3, ls="--", label="表层（无海绵）")
ax.plot(x, lock(B, 2), color="#7f8c8d", lw=1.0, label="近底（有海绵）")
ax.axhline(0, color="0.6", lw=0.8)
ax.axvspan(120, 150, color="#f39c12", alpha=0.18)
ax.axhline(0.8, color="#27ae60", lw=0.9, ls=":")
ax.text(150, 0.86, "cos=0.8", color="#27ae60", fontsize=9)
ax.annotate("脊区表层 cos 中位 -0.89\n（反相锁：|cos| 高，仍是定相关系）", xy=(135, -0.89), xytext=(60, -0.95),
            fontsize=10, color="#2c7fb8",
            arrowprops=dict(arrowstyle="->", color="#2c7fb8", lw=1.0))
ax.annotate("脊区近底 cos 中位 0.21\n（列间差异大，锁相不纯）", xy=(135, 0.21), xytext=(160, 0.45),
            fontsize=10, color="#c0392b",
            arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.0))
ax.set_ylabel("相位锁 cos(2φ₂-φ₄)"); ax.set_ylim(-1.05, 1.05)
ax.legend(fontsize=9, loc="lower left", frameon=False, ncol=3)
ax.set_title("(b) 相位锁（只在斜压 M2>0.01 m/s 的列上算）：反相也算锁", fontsize=12, loc="left")

ax = axes[2]
ax.plot(x, A["amp_e2"], color="#2c3e50", lw=1.6, label="无海绵")
ax.plot(x, B["amp_e2"], color="#e67e22", lw=1.3, ls="--", label="20 km 海绵×2")
ax.axhline(0.3357, color="#c0392b", lw=0.9, ls=":", label="强迫振幅 0.336 m")
ax.set_ylabel("水面 M2 振幅 (m)"); ax.set_ylim(0.27, 0.37)
ax.set_xlabel("沿断面距离 x (km)")
ax.legend(fontsize=9, loc="lower right", frameon=False, ncol=3)
ax.set_title("(c) 水位包络：起伏 1.15 倍，海绵层没改变主体", fontsize=12, loc="left")

for ax in axes:
    ax.grid(alpha=0.25, lw=0.5)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
fig.tight_layout()
out = os.path.join(FIG, "图12_真值非线性沿程诊断.png")
fig.savefig(out, dpi=170, bbox_inches="tight")
print("已保存:", out)
