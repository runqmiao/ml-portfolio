#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""30_diag_modes.py — 模态诊断图 fig_mode_diag.png.
回答：FD 解是不是 mode 0 正压波？垂向结构对不对？地形有没有起作用？
"""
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

d = np.load(os.path.join(RES, "fd_damped_R-NW5_e10.npz"))
dm = np.load(os.path.join(RES, "diag_modes_RNW5.npz"))
psi = d["psi"]; wet = d["wet"]; zc = d["zc"]; xc = d["xc"]; H = d["H"]; kbot = d["kbot"]
dz = float(abs(zc[1] - zc[0]))

fig, ax = plt.subplots(2, 2, figsize=(13, 9))

# (a) 模态能量占比随 x
a = ax[0, 0]
xs = dm["x"]; fr = dm["frac"]
a.plot(xs / 1e3, np.log10(np.maximum(fr[:, 0], 1e-8)), "k-", lw=2, label="mode 1")
a.plot(xs / 1e3, np.log10(np.maximum(fr[:, 1], 1e-8)), "tab:red", label="mode 2")
a.plot(xs / 1e3, np.log10(np.maximum(fr[:, 2], 1e-8)), "tab:orange", label="mode 3")
a.plot(xs / 1e3, np.log10(np.maximum(fr[:, 3], 1e-8)), "tab:olive", label="mode 4")
a.set_ylim(-6, 0.3)
a.set_xlabel("x [km]"); a.set_ylabel("log10 能量占比")
a.set_title("(a) R-NW5：逐列局地模态分解（B 加权）\n mode1 均值 0.990，mode2 最大 0.12（斜坡段）")
a.legend(fontsize=8); a.grid(alpha=0.3, which="both")

# (b) 单列垂向剖面：ψ, u=−ψ_z, w=ψ_x
a = ax[0, 1]
i = 40
kb = int(kbot[i]); z = zc[:kb + 1]
col = psi[i, :kb + 1]
u = -np.gradient(col, dz)
w = (psi[i + 1, :kb + 1] - psi[i - 1, :kb + 1]) / (2 * float(d["dx"]))
for arr, lab, c in [(col.real, "Re ψ", "k"), (u.real, "Re u = −∂ψ/∂z", "tab:red"), (w.real, "Re w = ∂ψ/∂x", "tab:blue")]:
    a.plot(arr / np.abs(arr).max(), z, c, label=lab)
a.axvline(0, color="gray", lw=0.8)
a.set_xlabel("归一化振幅"); a.set_ylabel("z [m]")
a.set_title(f"(b) x={xc[i]/1e3:.0f} km, H={H[i]:.0f} m 的垂向剖面\nψ 单符号（= φ1 的鼓包）；u 变号 1 次；w 同 ψ")
a.legend(fontsize=8); a.grid(alpha=0.3)

# (c) Re u 的 2D 场
a = ax[1, 0]
G = np.full_like(psi.real, np.nan, dtype=float)
for j in range(len(xc)):
    kbj = int(kbot[j])
    if kbj < 2:
        continue
    colj = psi[j, :kbj + 1]
    uu = -np.gradient(colj, dz)
    uu[0] = 0; uu[-1] = 0
    G[j, :kbj + 1] = uu.real
G[~wet] = np.nan
vmax = np.nanpercentile(np.abs(G), 99)
m = a.pcolormesh(xc / 1e3, zc, G.T, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto")
a.plot(xc / 1e3, -H, "k-", lw=1)
plt.colorbar(m, ax=a, label="Re u")
a.set_xlabel("x [km]"); a.set_ylabel("z [m]")
a.set_title("(c) 水平速度 Re u 的 2D 场：上/下层反号，随地形变浅变短")

# (d) λ1(x) vs H(x)：地形对波长的作用
a = ax[1, 1]
idx = np.searchsorted(xc, xs)
Hsub = H[idx]
k1 = dm["k1"]
a.scatter(Hsub, 2 * np.pi / k1 / 1e3, s=12, c="tab:blue", label="R-NW5")
d5 = np.load(os.path.join(RES, "diag_modes_S5.npz"))
d5f = np.load(os.path.join(RES, "fd_damped_S5_e10.npz"))
H5 = d5f["H"][np.searchsorted(d5f["xc"], d5["x"])]
a.scatter(H5, 2 * np.pi / d5["k1"] / 1e3, s=12, c="tab:green", label="S5")
HH = np.linspace(150, 4000, 50)
a.set_xlabel("水深 H [m]"); a.set_ylabel("λ1 = 2π/k1 [km]")
a.set_title("(d) 局地 mode-1 波长随水深缩短（126→40 km）")
a.legend(fontsize=8); a.grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(DOC, "fig_mode_diag.png")
plt.savefig(out, dpi=140)
print("saved", out)