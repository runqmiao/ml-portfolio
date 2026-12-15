#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""74_modal_decomp.py —— 对 2DV 算例做垂向模态分解，判断各模态是行波还是驻波。

步骤：
1) 从 ts.ic 取每个断面的层结（T/S 按层，z 随 H 拉伸）；
2) 线性状态方程算 ρ(z)，再算 N²(z)，插到等距网格（底→上）；
3) 调 celtpy.modes.vertical_modes 求 φ_n（∫φ²dz=H）；
4) 对 M2 斜压 u 的复振幅 U(z,x) 投影 a_n(x)=∫U φ_n dz / H；
5) 输出各模态振幅/相位沿 x，并给出节点比、相位跨度、是否为行波。
"""
import os, glob, json
import numpy as np
import netCDF4 as nc
import sys

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
from celtpy.modes import vertical_modes

CASE = sys.argv[1] if len(sys.argv) > 1 else "schism_2dv_ridge"
OM = 1.405189028e-04
G, RHO0 = 9.81, 1027.0
ALPHA, BETA = 2.0e-4, 7.5e-4
T_REF, S_REF = 10.0, 34.7

CASE_DIR = os.path.join(PROJ, CASE)
OUTD = os.path.join(CASE_DIR, "outputs")

# ---------- 网格与层结（ts.ic） ----------
hl = open(os.path.join(CASE_DIR, "hgrid.gr3")).read().split("\n")
nn = int(hl[1].split()[1]); nx = nn // 2
H = np.array([float(hl[2 + i].split()[3]) for i in range(nx)])
xs = np.arange(nx, dtype=float)

ts_lines = open(os.path.join(CASE_DIR, "ts.ic")).read().split("\n")
nvrt = int(ts_lines[0].split()[0])
nprof = (len([l for l in ts_lines if l.strip()]) - 1) // nvrt
prof = np.zeros((nx, nvrt, 3))
k = 1
for i in range(min(nprof, nx)):
    for j in range(nvrt):
        v = ts_lines[k].split(); k += 1
        prof[i, j] = [float(v[1]), float(v[2]), float(v[3])]
if nprof < nx:                     # 只有一个剖面：按相对深度插值到各断面
    z0, T0, S0 = prof[0, :, 0], prof[0, :, 1], prof[0, :, 2]
    for i in range(1, nx):
        zi = np.linspace(-H[i], 0.0, nvrt)
        prof[i, :, 0] = zi
        prof[i, :, 1] = np.interp(zi, z0, T0)
        prof[i, :, 2] = np.interp(zi, z0, S0)

def n2_profile(i, dz=5.0):
    """返回等距网格（自底向上）的 N² 与深度向量长度。"""
    z = prof[i, :, 0]; T = prof[i, :, 1]; S = prof[i, :, 2]
    rho = RHO0 * (1 - ALPHA * (T - T_REF) + BETA * (S - S_REF))
    zm = 0.5 * (z[:-1] + z[1:])
    drho = np.diff(rho) / np.diff(z)
    N2 = -(G / RHO0) * drho
    N2 = np.maximum(N2, 1e-8)
    nz = int(np.floor(H[i] / dz))
    zu = -H[i] + (np.arange(nz) + 0.5) * dz
    N2u = np.interp(zu, zm, N2)
    return dz, N2u

# ---------- 读 M2 复振幅 ----------
ts, uu, zc = [], [], []
for f in sorted(glob.glob(os.path.join(OUTD, "schout_*.nc"))):
    try:
        d = nc.Dataset(f)
        if d.variables["time"].shape[0] < 1:
            d.close(); continue
        ts.append(float(d.variables["time"][0]))
        uu.append(np.array(d.variables["hvel"][0, :, :, 0]).astype(float))
        zc.append(np.array(d.variables["zcor"][0]).astype(float))
        d.close()
    except Exception:
        pass
t = np.array(ts) / 86400.0
uu, zc = np.array(uu), np.array(zc)
o = np.argsort(t); t, uu, zc = t[o], uu[o], zc[o]
uu = uu[:, :nx, :]; zc = zc[:, :nx, :]
dzm = np.diff(np.concatenate([(-H)[None, :, None] * np.ones((t.size, 1, 1)), zc], axis=2), axis=2)
ubt = (uu * dzm).sum(2) / dzm.sum(2)
ubc = uu - ubt[:, :, None]

sel = t >= (t[-1] - 5.0)
tt = t[sel] * 86400.0
A = np.stack([np.ones_like(tt), np.cos(OM * tt), np.sin(OM * tt)], axis=1)
coef = np.linalg.pinv(A) @ ubc[sel].reshape(sel.sum(), -1)
amp = np.hypot(coef[1], coef[2]).reshape(ubc.shape[1:])
# 复振幅：U = c + i s（cos 为实部）；相位为 arctan2(s, c)
U = (coef[1] + 1j * coef[2]).reshape(ubc.shape[1:])

# ---------- 逐断面模态分解 ----------
XSTEP = 5
xs_use = np.arange(20, 241, XSTEP)
res = {"x_km": xs_use.tolist(), "modes": {}, "C1": [], "C2": [], "C3": []}
nmodes = 3
coef_m = np.zeros((len(xs_use), nmodes), dtype=complex)
for ii, xi in enumerate(xs_use):
    i = int(xi)
    dz, N2u = n2_profile(i)
    nfloor = int((N2u <= 1.5 * OM ** 2).sum())
    N2u = np.maximum(N2u, 1.5 * OM ** 2)   # 深水弱层结处抬到刚过 ω²，避免无传播模态
    phi, C = vertical_modes(dz, N2u, OM)
    # 经验检验：phi 与 N2 同为“底→表”排列，无需翻转（库注释里的“bottom”实为表层）
    nz = N2u.size
    zu = -H[i] + (np.arange(nz) + 0.5) * dz
    res["C1"].append(float(C[0])); res["C2"].append(float(C[1])); res["C3"].append(float(C[2]))
    res.setdefault("nfloor", []).append(nfloor)
    ztop = zc[-1, i, :]                       # 各层界面
    zbot = np.concatenate([[-H[i]], ztop[:-1]])
    zmid = 0.5 * (ztop + zbot)
    Ur = np.interp(zu, zmid, U[i, :].real)
    Ui = np.interp(zu, zmid, U[i, :].imag)
    Uc = Ur + 1j * Ui
    for m in range(nmodes):
        ph = phi[:, m]
        coef_m[ii, m] = np.trapezoid(Uc * ph, zu) / H[i]

labels = {0: "bt", 1: "m1", 2: "m2"}
etot = (np.abs(coef_m) ** 2).sum()
for m in range(nmodes):
    a = np.abs(coef_m[:, m]); p = np.angle(coef_m[:, m])
    ratio = float(a.min() / a.max())
    # 相位：只在振幅>50%峰值的点上做“分段差值”判断是否 0/180 跳变
    good = a > 0.5 * a.max()
    dphi = np.degrees(np.angle(np.exp(1j * np.diff(p))))
    span = float(np.degrees(np.angle(np.exp(1j * (p[-1] - p[0])))))
    res["modes"][labels[m]] = dict(
        amp_max=float(a.max()), amp_min=float(a.min()), node_ratio=ratio,
        phase_span_deg=span,
        dphase_abs_mean_deg=float(np.abs(dphi).mean()),
        frac_dphase_gt60=float((np.abs(dphi) > 60).mean()),
        phase_deg=[float(np.degrees(v)) for v in p],
        amp=[float(v) for v in a],
        energy_frac=float((a ** 2).sum() / etot))

out = os.path.join(PROJ, "results", "modal_decomp_%s.json" % CASE)
json.dump(res, open(out, "w"), ensure_ascii=False, indent=2)
print("C1/C2/C3 中位（m/s）：%.2f / %.2f / %.2f" %
      (np.median(res["C1"]), np.median(res["C2"]), np.median(res["C3"])))
for m in range(nmodes):
    d = res["modes"][labels[m]]
    print("%s: |a|max %.4f  能量占比 %.0f%%  node/anti %.2f  首尾相位差 %.0f°  |Δφ|均值 %.1f°  跳变>60°比例 %.0f%%"
          % (labels[m], d["amp_max"], 100 * d["energy_frac"], d["node_ratio"], d["phase_span_deg"],
             d["dphase_abs_mean_deg"], 100 * d["frac_dphase_gt60"]))
print("saved", out)
