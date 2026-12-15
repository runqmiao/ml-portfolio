#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
40_q_profile_forcing.py
把 Q 从"边界一个标量"升级成"沿程分布 Q(x) = u_bt(x)·H(x)"（u_bt 取自 SCHISM 的
M2 正压幅值包络），用统一层结跑骨架，再看能不能复现 SCHISM 的沿程振幅包络。

判的是：那 10 倍差到底是 (a) 标定常数，还是 (b) SCHISM 盆内驻波放大。
用 pyschism 环境（要 seawater 算 N²）。
"""
import os, sys, json
import numpy as np
import seawater as sw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
CASE = os.path.join(ROOT, "schism_2dv")
OUT = os.path.join(ROOT, "synthetic", "physics")
NPZ = os.path.normpath(os.path.join(ROOT, "..", "验证",
                                    "section_start116_20p5_pass_TJA1_250km_1024pts_results.npz"))
OM = 2 * np.pi / (12.4 * 3600)
TJ_KM = 151.8

# ---- 层结（同 38） ----
raw = np.genfromtxt(os.path.join(CASE, "ts.ic"), skip_header=1)
z_ic, T, S = raw[:, 1], raw[:, 2], raw[:, 3]
rho = sw.dens(S, T, np.abs(z_ic))
N2_ic = np.clip(9.81 / 1000.0 * np.gradient(rho, -z_ic), 1e-6, None)
d_asc, N2_asc = (-z_ic)[::-1], N2_ic[::-1]

d = np.load(NPZ)
H0 = np.asarray(d["H_profile"], float).ravel()
x = np.asarray(d["x_out"], float).ravel()
z = np.asarray(d["z_out"], float).ravel()
X = np.asarray(d["X_km"], float).ravel()[:-1] * 1e3


def gauss(y, sigma):
    n = int(4 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / sigma) ** 2); k /= k.sum()
    return np.convolve(np.pad(y, n, mode="edge"), k, mode="same")[n:-n]


Hs = gauss(H0, 5)
N2_new = np.interp(z, d_asc, N2_asc)
N2_all = np.tile(N2_new[:, None], (1, H0.size)).T

# ---- Q(x)：SCHISM 的 M2 正压幅值 × 水深 ----
ub = np.load(os.path.join(OUT, "schism_ubt_envelope.npz"))
xm, aub = ub["xm"], ub["amp_ubt"]
Qx = np.interp(X / 1e3, xm, aub) * Hs[:-1]
print("Q(x)：中位 %.1f，TJ %.1f，最大 %.1f m²/s（原先标量 Q=19.5）"
      % (np.median(Qx), np.interp(TJ_KM, np.arange(Qx.size) * 0.244, Qx), Qx.max()))

from celtpy import celt                     # noqa: E402
env = {}
for nu in (1e-2, 0.0):
    sol = celt(Hs, X, np.zeros(10, complex), np.zeros(10, complex), N2_all, OM,
               0.0, nu, x, z, nmodes=10, Q=Qx, verbose=False)
    sol["z_out"] = z
    nb = np.zeros(x.size)
    sf = np.zeros(x.size)
    for i in range(x.size):
        u = np.abs(sol["u"][i]); inH = z <= Hs[i]
        nb[i] = np.interp(0.98 * Hs[i], z[inH], u[inH])
        sf[i] = np.interp(0.02 * Hs[i], z[inH], u[inH])
    env[f"nu{nu:g}"] = dict(nb=nb, sf=sf)
    i_tj = int(np.argmin(np.abs(x - TJ_KM * 1e3)))
    print(f"ν={nu:g}：TJ 近底 {nb[i_tj]:.4f} 表层 {sf[i_tj]:.4f} 表/底 {sf[i_tj]/nb[i_tj]:.2f} "
          f"；沿程最大近底 {nb.max():.4f}")

# ---- 与 SCHISM 的包络比（形状比对，先各自归一化） ----
se = np.load(os.path.join(OUT, "schism_m2_envelope.npz"))
x_s, a_nb = se["xm"], se["amp_nb"]
for key in env:
    a = env[key]["nb"]
    a_on = np.interp(x_s, x / 1e3, a)
    m = (x_s >= 20) & (x_s <= 240) & (a_nb > 0.002)   # 丢掉 SCHISM 的数值零
    rn = np.corrcoef(a_on[m] / np.median(a_on[m]), a_nb[m] / np.median(a_nb[m]))[0, 1]
    print(f"   {key}: 归一化包络相关 r = {rn:.3f}  （有效点 {m.sum()}）")

np.savez(os.path.join(OUT, "q_profile_forcing.npz"), x=x,
         **{f"{k}_nb": v["nb"] for k, v in env.items()},
         **{f"{k}_sf": v["sf"] for k, v in env.items()}, Qx=Qx)
print("->", os.path.join(OUT, "q_profile_forcing.npz"))
