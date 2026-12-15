#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""76_reflect_celt.py —— 给 CELT 的浅端加反射系数，看能否拟合驻波型真值。

背景：SCHISM 2DV 真值的 mode-1 是“部分驻波”（R≈0.78–0.96），而 CELT 原版
在末断面强制 B=B0（默认 0）＝完美辐射，基与真值不匹配。

做法：
1) 把断面翻转成“深端 x=0 → 浅端 x=L”（CELT 约定 A 向 +x 传播）；
2) 用 ts.ic 的层结在 5 m 等距网格上重建 N²（深层抬到 1.5ω²）；
3) 深端只给正压入射 A0[0]=真值深端深度平均 u，浅端用 Robin 条件
   B = r·A，其中正压模 r0=-exp(2ik0 L)（岸边是墙），斜压模
   rn=-R·exp(2ikn L)，R 取 0 / 0.3 / 0.78 / 0.96；
4) 把 CELT 与真值都投影到同一套 φ_n 上，比较 mode-1 复振幅的
   复相关系数 γ、最优 α 与残差 R²。

用法：python 76_reflect_celt.py [case] [R1,R2,...]
"""
import os, sys, json, glob
import numpy as np
import netCDF4 as nc

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from celtpy import celt, precompute_modes
from celtpy.modes import vertical_modes

matplotlib.rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC",
                                         "Arial Unicode MS", "SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

CASE = sys.argv[1] if len(sys.argv) > 1 else "schism_2dv_openbc3"
RS = [float(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0.0, 0.3, 0.78, 0.96]
OM = 1.405189028e-04
F_COR = 5.11e-5           # 20.5°N：2Ω sin(20.5°)
G, RHO0 = 9.81, 1027.0
ALPHA, BETA = 2.0e-4, 7.5e-4
T_REF, S_REF = 10.0, 34.7
DZ = 5.0
NM = 4                     # 正压 + 3 个斜压模

CASE_DIR = os.path.join(PROJ, CASE)

# ---------- 网格 ----------
hl = open(os.path.join(CASE_DIR, "hgrid.gr3")).read().split("\n")
nn = int(hl[1].split()[1]); nx = nn // 2
H_shallow_first = np.array([float(hl[2 + i].split()[3]) for i in range(nx)])
H = H_shallow_first[::-1].copy()                 # 深端在前
s = np.arange(nx, dtype=float) * 1000.0          # 深端 x=0
L = s[-1]
X = 0.5 * (s[1:] + s[:-1])

# ---------- ts.ic 层结 ----------
ts_lines = open(os.path.join(CASE_DIR, "ts.ic")).read().split("\n")
nvrt = int(ts_lines[0].split()[0])
nprof = (len([l for l in ts_lines if l.strip()]) - 1) // nvrt
profS = np.zeros((nx, nvrt, 3))                  # 浅端在前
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
prof = profS[::-1].copy()                        # 深端在前


def n2_bottom_up(i):
    z = prof[i, :, 0]; T = prof[i, :, 1]; S = prof[i, :, 2]
    rho = RHO0 * (1 - ALPHA * (T - T_REF) + BETA * (S - S_REF))
    zm = 0.5 * (z[:-1] + z[1:])
    N2 = -(G / RHO0) * (np.diff(rho) / np.diff(z))
    N2 = np.maximum(N2, 1e-8)
    nz = int(np.floor(H[i] / DZ))
    zu = -H[i] + (np.arange(nz) + 0.5) * DZ
    return zu, np.maximum(np.interp(zu, zm, N2), 1.5 * OM ** 2)


Hmax = H.max()
Nz = int(np.floor(Hmax / DZ))
Z = -Hmax + (np.arange(Nz) + 0.5) * DZ           # 负值，底→表
N2_surf_first = np.zeros((nx, Nz))
nfloor_tot = 0
for i in range(nx):
    zu, N2u = n2_bottom_up(i)
    col = np.full(Nz, N2u[0])
    col[Nz - zu.size:] = N2u                     # 底→表
    N2_surf_first[i, :] = col[::-1]              # 表→底（CELT 约定）
    nfloor_tot += int((N2u <= 1.5 * OM ** 2).sum())

# ---------- CELT 模态基（与求解器内部同一套） ----------
N2b = np.flipud(N2_surf_first.T)                  # (Nz, nsec) 底→表
phi, c_ref, k_ref = precompute_modes(H, N2b, Z, DZ, OM, F_COR, NM, verbose=False)

# ---------- 真值 M2 复振幅 ----------
harm = os.path.join(PROJ, "synthetic", "physics", "harmonics_%s.json" % CASE)
npz = np.load(harm.replace(".json", ".npz"))
amp = npz["amp_u2"][:, :, 0] if npz["amp_u2"].ndim == 3 else npz["amp_u2"]
pha = npz["pha_u2"][:, :, 0] if npz["pha_u2"].ndim == 3 else npz["pha_u2"]
U_truth_shallow = amp * np.exp(1j * pha)          # (nx, nvrt)，层 0=底
U_truth = U_truth_shallow[::-1].copy()            # 深端在前


def project_truth(i):
    """真值 → CELT 的 Z 网格 → 投影 a_n。"""
    zc = np.linspace(-H[i], 0.0, nvrt + 1)
    zmid = 0.5 * (zc[1:] + zc[:-1])
    zu = Z[Z <= 0]
    j0 = int(np.searchsorted(Z, -H[i]))
    idx = np.arange(j0, Nz)
    zz = Z[idx]
    Ur = np.interp(zz, zmid, U_truth[i, :].real)
    Ui = np.interp(zz, zmid, U_truth[i, :].imag)
    Uc = Ur + 1j * Ui
    a = np.array([np.trapezoid(Uc * phi[i][m, idx], zz) / H[i]
                  for m in range(NM)])
    return a


# ---------- 正压 M2：直接从 SCHISM 的深度平均 u 做调和 ----------
ts_l, u_l, z_l = [], [], []
for f in sorted(glob.glob(os.path.join(CASE_DIR, "outputs", "schout_*.nc"))):
    d = nc.Dataset(f)
    if d.variables["time"].shape[0] < 1:
        d.close(); continue
    ts_l.append(float(d.variables["time"][0]))
    u_l.append(np.array(d.variables["hvel"][0, :, :, 0]).astype(float))
    z_l.append(np.array(d.variables["zcor"][0]).astype(float))
    d.close()
tt = np.array(ts_l) / 86400.0
uu = np.array(u_l); zc = np.array(z_l)
o = np.argsort(tt); tt, uu, zc = tt[o], uu[o], zc[o]
uu = uu[:, :nx, :]; zc = zc[:, :nx, :]
dzm = np.diff(np.concatenate([(-H_shallow_first)[None, :, None] *
                              np.ones((tt.size, 1, 1)), zc], axis=2), axis=2)
ubt = (uu * dzm).sum(2) / dzm.sum(2)
sel = tt >= (tt[-1] - 5.0)
Afit = np.stack([np.ones(sel.sum()), np.cos(OM * tt[sel] * 86400.0),
                 np.sin(OM * tt[sel] * 86400.0)], axis=1)
cf = np.linalg.pinv(Afit) @ ubt[sel]
u_bt_shallow = (cf[1] + 1j * cf[2])
u_bt = u_bt_shallow[::-1][0]                     # 深端、深端在前
print("正压 M2 u：深端 %.3f cm/s，中段峰值 %.3f cm/s"
      % (100 * abs(u_bt), 100 * np.max(np.abs(u_bt_shallow))))

# ---------- 边界条件 ----------
A0 = np.zeros(NM, dtype=complex); A0[0] = u_bt
B0 = np.zeros(NM, dtype=complex)


def r_vector(R):
    # 正压模：岸边近似全反射；斜压模：反射幅度 R
    rr = np.zeros(NM, dtype=complex)
    rr[0] = -np.exp(2j * k_ref[0, -1] * L)
    for n in range(1, NM):
        rr[n] = -R * np.exp(2j * k_ref[n, -1] * L)
    return rr


z_out = -Z                                        # 正值，与 Z 对齐
ix_win = (s >= 20e3) & (s <= 240e3)
a_truth = np.array([project_truth(i) for i in range(nx)])   # (nx, NM)

res = {"case": CASE, "R": {}, "A0_bt": float(abs(u_bt)),
       "c1_med": float(np.median(c_ref[1])), "L_km": L / 1e3}
curves = {}
for R in RS:
    sol = celt(H, X, A0, B0, N2_surf_first, OM, F_COR, 0.0, s, z_out,
               nmodes=NM, r_end=r_vector(R), verbose=False)
    a_c = np.zeros((nx, NM), dtype=complex)
    for i in range(nx):
        j0 = int(np.searchsorted(Z, -H[i]))
        idx = np.arange(j0, Nz)
        a_c[i, :] = [np.trapezoid(sol["u"][i, idx] * phi[i][m, idx], Z[idx]) / H[i]
                     for m in range(NM)]
    at = a_truth[ix_win, 1]; ac = a_c[ix_win, 1]
    gamma = float(abs(np.sum(at * np.conj(ac)) /
                      np.sqrt(np.sum(abs(at) ** 2) * np.sum(abs(ac) ** 2))))
    alpha = complex(np.sum(at * np.conj(ac)) / np.sum(abs(ac) ** 2))
    resi = float(np.sum(abs(at - alpha * ac) ** 2) / np.sum(abs(at) ** 2))
    node = float(np.min(abs(ac)) / np.max(abs(ac)))
    curves[R] = (np.abs(a_c[:, 1]), np.abs(a_truth[:, 1]))
    res["R"][str(R)] = dict(gamma=gamma, alpha=float(abs(alpha)),
                            alpha_phase_deg=float(np.degrees(np.angle(alpha))),
                            r2=1 - resi, node_ratio_celt=node,
                            amp_max_celt=float(np.max(abs(ac))),
                            amp_max_truth=float(np.max(abs(at))),
                            nfloor=nfloor_tot)
    print("R=%.2f  γ=%.3f  |α|=%.3f (φ=%.0f°)  R²=%.3f  节点比=%.2f  |a|峰值 %.3f/%.3f m/s"
          % (R, gamma, abs(alpha), np.degrees(np.angle(alpha)), 1 - resi, node,
             np.max(abs(ac)), np.max(abs(at))))

json.dump(res, open(os.path.join(PROJ, "results", "reflect_celt_%s.json" % CASE), "w"),
          ensure_ascii=False, indent=2)

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(s[ix_win] / 1e3, curves[RS[0]][1][ix_win] / curves[RS[0]][1][ix_win].max(),
        "k--", lw=1.6, label="真值 mode-1（归一）")
for R in RS:
    ax.plot(s[ix_win] / 1e3, curves[R][0][ix_win] / max(np.max(curves[R][0][ix_win]), 1e-30),
            lw=1.3, label="CELT R=%.2f（归一）" % R)
ax.set_xlabel("x (km)，深端→浅端"); ax.set_ylabel("|a₁| / max")
ax.set_title("%s：浅端反射系数对 mode-1 形态的影响" % CASE, fontsize=10)
ax.grid(alpha=0.25); ax.legend(fontsize=8)
outp = os.path.join(PROJ, "results", "reflect_celt_%s.png" % CASE)
fig.savefig(outp, dpi=170); fig.savefig(outp.replace(".png", ".pdf"))
print("saved", outp, "| nfloor总点数", nfloor_tot)
