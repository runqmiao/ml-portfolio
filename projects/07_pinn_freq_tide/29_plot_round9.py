#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""29_plot_round9.py — 第 9 轮（泛化检验：ε 扫描 + 换断面）汇总图 fig_damped_round9.png."""
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Hiragino Sans GB", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
DOC = os.path.join(HERE, "docs")


def parse(fn):
    s, r = [], []
    with open(fn) as f:
        for line in f:
            m = re.match(r"\[\s*(\d+)\]\s+L=\S+\s+relL2=([0-9.]+)", line)
            if m:
                s.append(int(m.group(1))); r.append(float(m.group(2)))
    return np.array(s), np.array(r)


fig, ax = plt.subplots(2, 2, figsize=(13, 9))

# (a) ε=0.05, S5: 3000 步 schedule 不够；12000 步后过线
a = ax[0, 0]
s3 = [0, 500, 1000, 1500, 2000, 2500, 2999]
r3 = [1.0050, 0.0926, 0.0737, 0.0663, 0.0624, 0.0607, 0.0604]
s_i, r_i = parse(os.path.join(RES, "pinn_pre_ilu_S5_e05.log"))
s_e, r_e = parse(os.path.join(RES, "tmp_e05_exact12k.log"))
s_e4, r_e4 = parse(os.path.join(RES, "pinn_pre_exact_S5_e05.log"))
a.plot(s_i, np.log10(r_i), "tab:green", lw=2, label="ILU（12000 步 schedule）→ 0.0349")
a.plot(s_e, np.log10(r_e), "tab:blue", ls="--", label="exact（12000 步）→ 0.0351")
a.plot(s3, np.log10(r3), "tab:green", ls=":", alpha=0.7, label="ILU（3000 步 schedule）→ 0.0604")
a.plot(s_e4, np.log10(r_e4), "tab:blue", ls=":", alpha=0.7, label="exact（4000 步）→ 0.0545")
a.axhline(np.log10(0.05), color="k", ls="--", lw=1)
a.text(100, np.log10(0.05) + 0.05, "target 0.05", fontsize=9)
a.set_xlabel("step"); a.set_ylabel("log10 relL2")
a.set_title("(a) ε=0.05（S5）：不是不行，是 3000 步没跑够")
a.legend(fontsize=7.5); a.grid(alpha=0.3)

# (b) 换断面 R-NW5（ε=0.1）：ILU vs none
a = ax[0, 1]
s_i2, r_i2 = parse(os.path.join(RES, "pinn_pre_ilu_R-NW5_e10.log"))
s_n2, r_n2 = parse(os.path.join(RES, "pinn_pre_none_R-NW5_e10.log"))
a.plot(s_i2, np.log10(r_i2), "tab:green", lw=2, label="ILU drop 1e-4, fill 50 → 0.0226")
a.plot(s_n2, np.log10(r_n2), "tab:gray", label="none（普通残差）→ 0.8810")
a.axhline(np.log10(0.05), color="k", ls="--", lw=1)
a.text(50, np.log10(0.05) + 0.08, "target 0.05", fontsize=9)
a.set_xlabel("step"); a.set_ylabel("log10 relL2")
a.set_title("(b) 换断面 R-NW5（3943→178 m，328 km）：同样直接过")
a.legend(fontsize=8); a.grid(alpha=0.3)

# (c) R-NW5 FD 参考解
a = ax[1, 0]
d = np.load(os.path.join(RES, "fd_damped_R-NW5_e10.npz"))
wet = d["wet"]; xc = d["xc"]; zc = d["zc"]; H = d["H"]
g = d["psi"].copy(); g[~wet] = np.nan
vmax = np.nanpercentile(np.abs(g), 99)
m = a.pcolormesh(xc / 1e3, zc, np.real(g).T, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto")
a.plot(xc / 1e3, -H, "k-", lw=1)
plt.colorbar(m, ax=a, label="Re Ψ")
a.set_xlabel("x [km]"); a.set_ylabel("z [m]")
a.set_title("(c) R-NW5 的 FD 参考解 ReΨ（ε=0.1，residual 6e-14）")

# (d) 四个过线配置汇总
a = ax[1, 1]
names = ["入射 S5\nε=0.1", "生成 S5\nε=0.1", "入射 S5\nε=0.05", "入射 R-NW5\nε=0.1"]
vals = [0.0405, 0.0225, 0.0349, 0.0226]
cols = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
b = a.bar(names, vals, color=cols)
for bi, v in zip(b, vals):
    a.text(bi.get_x() + bi.get_width() / 2, v + 0.001, f"{v:.4f}", ha="center", fontsize=9)
a.axhline(0.05, color="k", ls="--", lw=1)
a.set_ylim(0, 0.06); a.set_ylabel("final relL2")
a.set_title("(d) ILU 预条件 PINN 四个配置全过线（none 基线 0.88–0.95）")
a.grid(alpha=0.3, axis="y")

plt.tight_layout()
out = os.path.join(DOC, "fig_damped_round9.png")
plt.savefig(out, dpi=140)
print("saved", out)