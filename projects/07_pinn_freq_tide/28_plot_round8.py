#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""28_plot_round8.py — 第 8 轮（正压潮—地形生成内潮模型）汇总图 fig_damped_round8.png."""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Hiragino Sans GB", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
DOC = os.path.join(HERE, "docs")

d = np.load(os.path.join(RES, "fd_gen_S5_e10.npz"))
ii, kk = d["ii"], d["kk"]
wet, xc, zc, H = d["wet"], d["xc"], d["zc"], d["H"]
NX, NZ = wet.shape
bc = d["psi_bc"]

fig, ax = plt.subplots(2, 2, figsize=(13, 9))

# (a) 生成模型 FD 解的斜压部分（2D）
a = ax[0, 0]
G = np.full((NX, NZ), np.nan)
G[ii, kk] = np.real(bc)
G[~wet] = np.nan
vmax = np.nanpercentile(np.abs(G), 99)
m = a.pcolormesh(xc / 1e3, zc, G.T, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto")
a.plot(xc / 1e3, -H, "k-", lw=1)
plt.colorbar(m, ax=a, label="Re Ψ_bc")
a.set_xlabel("x [km]"); a.set_ylabel("z [m]")
a.set_title("(a) 生成模型 FD 解：斜压流函数 ReΨ_bc（Q=1 正压潮过地形）")

# (b) relL2 轨迹
a = ax[0, 1]
curve_none_s = [0, 500, 1000, 1500, 2000, 2500, 2999]
curve_none = [0.9822, 0.9443, 0.9284, 0.9137, 0.9046, 0.9004, 0.8996]
curve_ilu_s = [0, 500, 1000, 1500, 2000, 2500, 2999]
curve_ilu = [0.9822, 0.0374, 0.0285, 0.0252, 0.0234, 0.0226, 0.0225]
curve_ex_s = [0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 3999]
curve_ex = [0.9822, 0.0374, 0.0284, 0.0250, 0.0227, 0.0212, 0.0203, 0.0200, 0.0199]
a.plot(curve_none_s, curve_none, "tab:gray", label="none 预条件（普通残差）")
a.plot(curve_ilu_s, curve_ilu, "tab:green", label="ILU drop 1e-4, fill 50")
a.plot(curve_ex_s, curve_ex, "tab:blue", label="exact（P=A⁻¹，对照）")
a.axhline(0.05, color="k", ls="--", lw=1)
a.text(50, 0.06, "target 0.05", fontsize=9)
a.set_xlabel("step"); a.set_ylabel("relL2")
a.set_title("(b) 生成模型：预条件残差 PINN 的 relL2")
a.legend(fontsize=8); a.grid(alpha=0.3)

# (c) 最终 relL2 柱状（log10）
a = ax[1, 0]
names = ["none", "ILU\ndrop1e-4", "exact"]
vals = [0.8996, 0.0225, 0.0199]
colors = ["tab:gray", "tab:green", "tab:blue"]
b = a.bar(names, np.log10(vals), color=colors)
for bi, v in zip(b, vals):
    a.text(bi.get_x() + bi.get_width() / 2, np.log10(v) + 0.05, f"{v:.4g}", ha="center", fontsize=9)
a.axhline(np.log10(0.05), color="k", ls="--", lw=1)
a.set_ylabel("log10 (final relL2)")
a.set_title("(c) 最终 relL2（2000–4000 步）")
a.grid(alpha=0.3, axis="y")

# (d) 正压/斜压分量分解的误差
a = ax[1, 1]
x = np.arange(2)
w = 0.35
tot = [0.0225, 0.0199]
barc = [0.0362, 0.0321]
a.bar(x - w / 2, tot, w, label="总场 relL2", color="tab:green")
a.bar(x + w / 2, barc, w, label="斜压分量 relL2", color="tab:orange")
for xi, v in zip(x - w / 2, tot):
    a.text(xi, v + 0.001, f"{v:.3f}", ha="center", fontsize=9)
for xi, v in zip(x + w / 2, barc):
    a.text(xi, v + 0.001, f"{v:.3f}", ha="center", fontsize=9)
a.set_xticks(x); a.set_xticklabels(["ILU drop 1e-4", "exact"])
a.set_ylabel("relL2"); a.set_ylim(0, 0.05)
a.axhline(0.05, color="k", ls="--", lw=1)
a.set_title("(d) 斜压（内潮）分量也 <0.05")
a.legend(fontsize=8); a.grid(alpha=0.3, axis="y")

plt.tight_layout()
out = os.path.join(DOC, "fig_damped_round8.png")
plt.savefig(out, dpi=140)
print("saved", out)