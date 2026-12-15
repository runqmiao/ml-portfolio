#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""78_ab_decomp.py —— 把真值的 mode-1 复振幅分解成“向岸 / 离岸”两支（A、B）。

动机（文献口径）：
- Geoffroy, Kelly & Nycander (2025, GRL) 用 CELT + 正压潮流 Q 强迫，并明确写
  “ignore internal-tide reflections at the coast and impose radiation conditions
  at both boundaries for the baroclinic modes”；
- Kelly et al. (2013, GRL) 用 CELT 单位入射 mode-1 + 辐射边界，反射由地形产生。
所以“节点比 → R≈0.9 岸边反射”这个推断本身可能是错的：在生成区，向岸与离岸
两支振幅相当、净通量≈0，同样会给出深节点。这里直接把真值分成 A、B 两支。

做法：a1(x)（真值 mode-1 复振幅）≈ A(x)e^{iθ(x)} + B(x)e^{-iθ(x)}，
θ(x)=∫k1 dx，k1=sqrt(ω²-f²)/c1(x)；在滑动窗口内做最小二乘。

用法：python 78_ab_decomp.py [case]
"""
import os, sys, json, glob
import numpy as np
import netCDF4 as nc

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from celtpy import precompute_modes

matplotlib.rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC",
                                         "Arial Unicode MS", "SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

CASE = sys.argv[1] if len(sys.argv) > 1 else "schism_2dv_openbc3"
OM = 1.405189028e-04
F_COR = 5.11e-5
G, RHO0 = 9.81, 1027.0
ALPHA, BETA = 2.0e-4, 7.5e-4
T_REF, S_REF = 10.0, 34.7
DZ, NM = 5.0, 3
CASE_DIR = os.path.join(PROJ, CASE)

hl = open(os.path.join(CASE_DIR, "hgrid.gr3")).read().split("\n")
nn = int(hl[1].split()[1]); nx = nn // 2
H_shallow_first = np.array([float(hl[2 + i].split()[3]) for i in range(nx)])
H = H_shallow_first[::-1].copy()
s = np.arange(nx, dtype=float) * 1000.0
L = s[-1]
X = 0.5 * (s[1:] + s[:-1])

ts_lines = open(os.path.join(CASE_DIR, "ts.ic")).read().split("\n")
nvrt = int(ts_lines[0].split()[0])
nprof = (len([l for l in ts_lines if l.strip()]) - 1) // nvrt
profS = np.zeros((nx, nvrt, 3))
k = 1
for i in range(min(nprof, nx)):
    for j in range(nvrt):
        v = ts_lines[k].split(); k += 1
        profS[i, j] = [float(v[1]), float(v[2]), float(v[3])]
if nprof < nx:
    z0, T0, S0 = profS[0, :, 0], profS[0, :, 1], profS[0, :, 2]
    for i in range(1, nx):
        zi = np.linspace(-H_shallow_first[i], 0.0, nvrt)
        profS[i, :, 0] = zi
        profS[i, :, 1] = np.interp(zi, z0, T0)
        profS[i, :, 2] = np.interp(zi, z0, S0)
prof = profS[::-1].copy()


def n2_bottom_up(i):
    z = prof[i, :, 0]; T = prof[i, :, 1]; S = prof[i, :, 2]
    rho = RHO0 * (1 - ALPHA * (T - T_REF) + BETA * (S - S_REF))
    zm = 0.5 * (z[:-1] + z[1:])
    N2 = -(G / RHO0) * (np.diff(rho) / np.diff(z))
    N2 = np.maximum(N2, 1e-8)
    nz = int(np.floor(H[i] / DZ))
    zu = -H[i] + (np.arange(nz) + 0.5) * DZ
    return zu, np.maximum(np.interp(zu, zm, N2), 1.5 * OM ** 2)


Hmax = H.max(); Nz = int(np.floor(Hmax / DZ))
Z = -Hmax + (np.arange(Nz) + 0.5) * DZ
N2_surf_first = np.zeros((nx, Nz))
for i in range(nx):
    zu, N2u = n2_bottom_up(i)
    col = np.full(Nz, N2u[0]); col[Nz - zu.size:] = N2u
    N2_surf_first[i, :] = col[::-1]

N2b = np.flipud(N2_surf_first.T)
phi, c_ref, k_ref = precompute_modes(H, N2b, Z, DZ, OM, F_COR, NM + 1, verbose=False)

d = np.load(os.path.join(PROJ, "synthetic", "physics", "harmonics_%s.npz" % CASE))
U_truth = (d["amp_u2"] * np.exp(1j * d["pha_u2"]))[::-1].copy()
a1 = np.zeros(nx, dtype=complex)
for i in range(nx):
    zc40 = np.linspace(-H[i], 0.0, nvrt + 1)
    zmid = 0.5 * (zc40[1:] + zc40[:-1])
    j0 = int(np.searchsorted(Z, -H[i])); idx = np.arange(j0, Nz); zz = Z[idx]
    Uc = (np.interp(zz, zmid, U_truth[i, :].real) +
          1j * np.interp(zz, zmid, U_truth[i, :].imag))
    a1[i] = np.trapezoid(Uc * phi[i][1, idx], zz) / H[i]

# 相位累积 θ = ∫ k1 dx（自深端起）
k1 = np.sqrt(OM ** 2 - F_COR ** 2) / c_ref[1]
theta = np.concatenate([[0.0], np.cumsum(0.5 * (k1[1:] + k1[:-1]) * np.diff(s))])

half = 40e3; step = 5
xs, Rt, res_rel = [], [], []
Ab, Bb = [], []
for x0 in np.arange(20e3, 240e3 + 1, step * 1e3):
    m = (s >= x0 - half) & (s <= x0 + half)
    if m.sum() < 20:
        continue
    Bm = np.stack([np.exp(1j * theta[m]), np.exp(-1j * theta[m])], axis=1)
    coef, *_ = np.linalg.lstsq(Bm, a1[m], rcond=None)
    fit = Bm @ coef
    rel = np.linalg.norm(fit - a1[m]) / np.linalg.norm(a1[m])
    xs.append(x0 / 1e3); Rt.append(abs(coef[1]) / max(abs(coef[0]), 1e-30))
    res_rel.append(rel); Ab.append(abs(coef[0])); Bb.append(abs(coef[1]))
xs = np.array(xs); Rt = np.array(Rt); res_rel = np.array(res_rel)
Ab = np.array(Ab); Bb = np.array(Bb)

# 节点比作为对照
amp = np.abs(a1); win = (s >= 20e3) & (s <= 240e3)
node = amp[win].min() / amp[win].max()
i_d = int(np.argmin(np.abs(xs - 25))); i_s = int(np.argmin(np.abs(xs - 235)))
cg_d = np.sqrt(OM**2 - F_COR**2) / np.sqrt(OM**2 - F_COR**2) * c_ref[1, 0]
# 用模 1 群速（近似取 c1）与端部水深估算两端出射通量
Cd = 0.5 * RHO0 * c_ref[1, 0] * H[0] * Bb[i_d] ** 2 / 1e3
Cs = 0.5 * RHO0 * c_ref[1, -1] * H[-1] * Ab[i_s] ** 2 / 1e3
print("两端出射通量：深端 %.1f kW/m、浅端 %.1f kW/m" % (Cd, Cs))
out = {"case": CASE, "x_km": xs.tolist(), "R_local": Rt.tolist(),
       "A_abs": Ab.tolist(), "B_abs": Bb.tolist(),
       "conversion_kW_m": {"deep": float(Cd), "shallow": float(Cs)},
       "fit_resid": res_rel.tolist(), "node_ratio": float(node),
       "R_median": float(np.median(Rt)), "R_max": float(Rt.max())}
json.dump(out, open(os.path.join(PROJ, "results", "ab_decomp_%s.json" % CASE), "w"),
          ensure_ascii=False, indent=2)
print("节点比 %.3f；分两支后 |B|/|A|：中位 %.2f、最大 %.2f；拟合残差中位 %.2f"
      % (node, np.median(Rt), Rt.max(), np.median(res_rel)))

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(xs, Rt, "o-", ms=3, lw=1.2, label="|B|/|A|（滑动窗 80 km）")
ax.axhline(np.sqrt((1 - node) / (1 + node)), color="k", ls="--", lw=1,
           label="由节点比反推的等效 R = %.2f" % np.sqrt((1 - node) / (1 + node)))
ax.set_xlabel("x (km)，深端→浅端"); ax.set_ylabel("|B| / |A|")
ax.set_title("%s：真值 mode-1 的向岸/离岸分解" % CASE, fontsize=10)
ax.grid(alpha=0.25); ax.legend(fontsize=8)
outp = os.path.join(PROJ, "results", "ab_decomp_%s.png" % CASE)
fig.savefig(outp, dpi=170); fig.savefig(outp.replace(".png", ".pdf"))
print("saved", outp)
