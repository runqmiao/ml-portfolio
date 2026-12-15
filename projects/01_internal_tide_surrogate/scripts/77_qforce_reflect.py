#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""77_qforce_reflect.py —— 用观测（SCHISM）正压通量 Q(x) 强迫 CELT，再扫描浅端反射系数。

为什么另起一版：76 用“深端给正压入射”的方式，ridge 深端正压 u 只有 0.03 cm/s，
openbc3 也只有 1.6 cm/s，CELT 的斜压响应因此比真值小 3–7 倍，α/γ 不可比。
这里改成 CELT_Q 的做法：把真值的正压输送 Q(x)=H·u_bt(x) 在每一步注入，
斜压场完全由地形与层结产生，再叠加浅端反射 B=r·A。

用法：python 77_qforce_reflect.py [case] [R1,R2,...]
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

matplotlib.rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC",
                                         "Arial Unicode MS", "SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

CASE = sys.argv[1] if len(sys.argv) > 1 else "schism_2dv_ridge"
RS = [float(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0.0, 0.3, 0.6, 0.78, 0.96]
OM = 1.405189028e-04
NF = float(os.environ.get("NFLOOR", "1.5"))
QS = float(os.environ.get("QSIGN", "1"))
F_COR = 5.11e-5
G, RHO0 = 9.81, 1027.0
ALPHA, BETA = 2.0e-4, 7.5e-4
T_REF, S_REF = 10.0, 34.7
DZ = 5.0
NM = int(sys.argv[3]) if len(sys.argv) > 3 else 3   # 斜压模数（正压由 Q 给定）
NPRE = NM + 1
CASE_DIR = os.path.join(PROJ, CASE)

# ---------- 网格 ----------
hl = open(os.path.join(CASE_DIR, "hgrid.gr3")).read().split("\n")
nn = int(hl[1].split()[1]); nx = nn // 2
H_shallow_first = np.array([float(hl[2 + i].split()[3]) for i in range(nx)])
H = H_shallow_first[::-1].copy()
s = np.arange(nx, dtype=float) * 1000.0
L = s[-1]
X = 0.5 * (s[1:] + s[:-1])

# ---------- 层结 ----------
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
    return zu, np.maximum(np.interp(zu, zm, N2), NF * OM ** 2)


Hmax = H.max(); Nz = int(np.floor(Hmax / DZ))
Z = -Hmax + (np.arange(Nz) + 0.5) * DZ
N2_surf_first = np.zeros((nx, Nz))
nfloor_tot = 0
for i in range(nx):
    zu, N2u = n2_bottom_up(i)
    col = np.full(Nz, N2u[0]); col[Nz - zu.size:] = N2u
    N2_surf_first[i, :] = col[::-1]
    nfloor_tot += int((N2u <= NF * OM ** 2).sum())

# ---------- 正压 M2（SCHISM 深度平均 u 调和） ----------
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
u_bt_shallow = cf[1] + 1j * cf[2]
# 深端在前；SCHISM 的 +u 指向外海（经度增大），CELT 的 +x 指向岸 → 差一个负号
u_bt = -u_bt_shallow[::-1].copy()
Q_sec = QS * H * u_bt                              # 单宽输送 m²/s，向岸为正（QSIGN=-1 翻转相位）
if os.environ.get("QMODE", "vary") == "const":
    Q_sec = np.full(nx, Q_sec[0] * 1.0)             # 守恒输送：取深端值，全断面常数
Q_step = 0.5 * (Q_sec[1:] + Q_sec[:-1])
print("正压 M2 单宽输送 |Q| 峰值 %.2f m²/s（均值 %.2f）"
      % (np.abs(Q_sec).max(), np.abs(Q_sec).mean()))

# ---------- 模态基 ----------
N2b = np.flipud(N2_surf_first.T)
phi, c_ref, k_ref = precompute_modes(H, N2b, Z, DZ, OM, F_COR, NPRE, verbose=False)

# ---------- 真值斜压复振幅 ----------
d = np.load(os.path.join(PROJ, "synthetic", "physics", "harmonics_%s.npz" % CASE))
U_truth = (d["amp_u2"] * np.exp(1j * d["pha_u2"]))[::-1].copy()


def project_truth(i):
    zc40 = np.linspace(-H[i], 0.0, nvrt + 1)
    zmid = 0.5 * (zc40[1:] + zc40[:-1])
    j0 = int(np.searchsorted(Z, -H[i]))
    idx = np.arange(j0, Nz); zz = Z[idx]
    Uc = (np.interp(zz, zmid, U_truth[i, :].real) +
          1j * np.interp(zz, zmid, U_truth[i, :].imag))
    return np.array([np.trapezoid(Uc * phi[i][m + 1, idx], zz) / H[i]
                     for m in range(NM)])


A0 = np.zeros(NM, dtype=complex); B0 = np.zeros(NM, dtype=complex)


def r_vector(R):
    rr = np.zeros(NM, dtype=complex)
    for n in range(NM):
        rr[n] = -R * np.exp(2j * k_ref[n + 1, -1] * L)
    return rr


a_truth = np.array([project_truth(i) for i in range(nx)])
ix_win = (s >= 20e3) & (s <= 240e3)
res = {"case": CASE, "mode": "Q_forcing", "R": {}, "Q_peak": float(np.abs(Q_sec).max()),
       "c1_med": float(np.median(c_ref[1])), "nfloor": nfloor_tot}
curves = {}
for R in RS:
    sol = celt(H, X, A0, B0, N2_surf_first, OM, F_COR, 0.0, s, -Z,
               nmodes=NM, Q=Q_step, r_end=r_vector(R), verbose=False)
    a_c = np.zeros((nx, NM), dtype=complex)
    for i in range(nx):
        j0 = int(np.searchsorted(Z, -H[i]))
        idx = np.arange(j0, Nz)
        a_c[i, :] = [np.trapezoid(sol["u"][i, idx] * phi[i][m + 1, idx], Z[idx]) / H[i]
                     for m in range(NM)]
    at = a_truth[ix_win, 0]; ac = a_c[ix_win, 0]
    gamma = float(abs(np.sum(at * np.conj(ac)) /
                      np.sqrt(np.sum(abs(at) ** 2) * np.sum(abs(ac) ** 2))))
    alpha = complex(np.sum(at * np.conj(ac)) / np.sum(abs(ac) ** 2))
    resi = float(np.sum(abs(at - alpha * ac) ** 2) / np.sum(abs(at) ** 2))
    node = float(np.min(abs(ac)) / np.max(abs(ac)))
    ge = float(np.corrcoef(abs(at), abs(ac))[0, 1])
    sc = float(np.sum(abs(at) * abs(ac)) / np.sum(abs(ac) ** 2))
    res_env = float(np.sum((abs(at) - sc * abs(ac)) ** 2) / np.sum(abs(at) ** 2))
    xa_t = float(s[ix_win][int(np.argmax(abs(at)))] / 1e3)
    xa_c = float(s[ix_win][int(np.argmax(abs(ac)))] / 1e3)
    curves[R] = (np.abs(a_c[:, 0]), np.abs(a_truth[:, 0]))
    cre = float(np.mean(abs(ac)) / max(np.mean(abs(at)), 1e-30))
    res["R"][str(R)] = dict(gamma=gamma, env_mean_ratio=cre,
                            amp_range_celt=[float(np.min(abs(ac))), float(np.max(abs(ac)))],
                            amp_range_truth=[float(np.min(abs(at))), float(np.max(abs(at)))],
                            env_corr=ge, env_scale=sc, env_r2=1 - res_env,
                            peak_x_truth_km=xa_t, peak_x_celt_km=xa_c, alpha=float(abs(alpha)),
                            alpha_phase_deg=float(np.degrees(np.angle(alpha))),
                            r2=1 - resi, node_ratio_celt=node,
                            amp_max_celt=float(np.max(abs(ac))),
                            amp_max_truth=float(np.max(abs(at)))
                            )
    Cd = 0.5 * RHO0 * c_ref[1, 0] * H[0] * abs(sol["B"][0, 0]) ** 2 / 1e3
    Cs = 0.5 * RHO0 * c_ref[1, -1] * H[-1] * abs(sol["A"][0, -1]) ** 2 / 1e3
    print("   两端出射通量：深端 %.1f kW/m、浅端 %.1f kW/m" % (Cd, Cs))
    print("R=%.2f  γ=%.3f  |α|=%.2f (φ=%.0f°)  R²=%.3f  节点比=%.2f  |a1|峰 %.3f/%.3f m/s"
          % (R, gamma, abs(alpha), np.degrees(np.angle(alpha)), 1 - resi, node,
             np.max(abs(ac)), np.max(abs(at))))

json.dump(res, open(os.path.join(PROJ, "results", "qforce_reflect_%s.json" % CASE), "w"),
          ensure_ascii=False, indent=2)
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(s[ix_win] / 1e3, curves[RS[0]][1][ix_win] / curves[RS[0]][1][ix_win].max(),
        "k--", lw=1.6, label="真值 mode-1（归一）")
for R in RS:
    ax.plot(s[ix_win] / 1e3, curves[R][0][ix_win] / max(np.max(curves[R][0][ix_win]), 1e-30),
            lw=1.3, label="CELT+Q R=%.2f" % R)
ax.set_xlabel("x (km)，深端→浅端"); ax.set_ylabel("|a₁| / max")
ax.set_title("%s：Q 强迫下浅端反射系数对 mode-1 形态的影响" % CASE, fontsize=10)
ax.grid(alpha=0.25); ax.legend(fontsize=8)
outp = os.path.join(PROJ, "results", "qforce_reflect_%s.png" % CASE)
fig.savefig(outp, dpi=170); fig.savefig(outp.replace(".png", ".pdf"))
print("saved", outp)
