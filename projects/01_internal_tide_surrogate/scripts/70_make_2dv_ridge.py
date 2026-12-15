#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""70_make_2dv_ridge.py —— 局部山脊算例（验证“相位锁来自分布式生成”）

把连续陆坡换成 2400 m 平底 + 高斯山脊（脊顶 1500 m、半宽 25 km、x=125 km），
其余（层结、两端行波边界、海绵）沿用 openbc2。
若相位锁确实来自“沿坡处处生成”，本算例应出现向两侧自由传播的内潮（相位斜率明显）。
"""
import os, re, shutil, numpy as np
import netCDF4 as nc

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
SRC = os.path.join(PROJ, "schism_2dv_openbc2")
OUT = os.path.join(PROJ, "schism_2dv_ridge")
OM = 1.405189028e-04; G = 9.81
A0, PHA0 = 0.335667, 73.0834130
H_FLAT, H_RIDGE, X0, WIDTH = 2400.0, 1500.0, 125.0, 25.0

os.makedirs(OUT, exist_ok=True)
for fn in ["vgrid.in", "drag.gr3", "diffmin.gr3", "diffmax.gr3", "tvd.prop",
           "elev_nudge.gr3", "uv_nudge.gr3", "param.nml"]:
    shutil.copy2(os.path.join(SRC, fn), os.path.join(OUT, fn))

# ---- 新地形 ----
nx = 251
x = np.arange(nx, dtype=float) * 1.0
H = H_FLAT - (H_FLAT - H_RIDGE) * np.exp(-((x - X0) / WIDTH) ** 2)
print("脊顶 %.0f m @ x=%.0f km；最大坡度 %.1f m/km" %
      (H.min(), x[np.argmin(H)], np.abs(np.gradient(H)).max()))

def rewrite_grid(src, dst, title):
    L = open(src).read().split("\n")
    ne, nn = map(int, L[1].split())
    head = L[:2]
    nodes = []
    for i in range(nn):
        tok = L[2 + i].split()
        col = i % nx
        nodes.append("%s %s %s %.3f" % (tok[0], tok[1], tok[2], H[col]))
    body = L[2 + nn:]
    open(dst, "w").write("\n".join([title] + head[1:] + nodes + body))

rewrite_grid(os.path.join(SRC, "hgrid.gr3"), os.path.join(OUT, "hgrid.gr3"),
             "2DV ridge section (localized generation)")
rewrite_grid(os.path.join(SRC, "hgrid.ll"), os.path.join(OUT, "hgrid.ll"),
             "2DV ridge section lon/lat")

# ---- 初始层结：沿用原断面 node1 的 T/S(z) ----
L = open(os.path.join(SRC, "ts.ic")).read().split("\n")
nvrt = int(L[0])
prof = np.array([[float(v) for v in L[1 + i].split()[1:]] for i in range(nvrt)])
z0, T0, S0 = prof[:, 0], prof[:, 1], prof[:, 2]
order = np.argsort(z0); z0, T0, S0 = z0[order], T0[order], S0[order]

# 与原 ts.ic 一致：层位取 linspace(-H, 0, nvrt)（首层贴底、末层贴面）
with open(os.path.join(OUT, "ts.ic"), "w") as f:
    f.write("%d\n" % nvrt)
    for j in range(2):                     # 两排节点
        for i in range(nx):
            z = np.linspace(-H[i], 0, nvrt)
            T = np.interp(z, z0, T0); S = np.interp(z, z0, S0)
            for k in range(nvrt):
                f.write("%d %.4f %.4f %.4f\n" % (k + 1, z[k], T[k], S[k]))

# ---- 两端行波边界（平底，同振幅，相位按 c*sqrt(gH) 滞后）----
c0 = np.sqrt(G * H_FLAT); lag = np.degrees(OM * 250e3 / c0)
bt = open(os.path.join(SRC, "bctides.in")).read().rstrip().split("\n")[:7]
new_bt = bt + ["2 nope",
               "2 3 4 0 0 ! deep end: incident M2 + Flather",
               "m2", "%.6f %.7f" % (A0, PHA0), "%.6f %.7f" % (A0, PHA0),
               "2 3 4 0 0 ! far end: transmitted M2 + Flather",
               "m2", "%.6f %.7f" % (A0, PHA0 - lag), "%.6f %.7f" % (A0, PHA0 - lag)]
open(os.path.join(OUT, "bctides.in"), "w").write("\n".join(new_bt) + "\n")
print("相位滞后 %.1f°" % lag)

# ---- uv3D.th.nc ----
src = nc.Dataset(os.path.join(SRC, "uv3D.th.nc"))
ts = np.array(src.variables["time_series"][:]); tt = np.array(src.variables["time"][:])
step = float(src.variables["time_step"][0]); nz = ts.shape[2]; src.close()
eta1 = A0 * np.cos(OM * tt * 3600 - np.deg2rad(PHA0))
eta2 = A0 * np.cos(OM * tt * 3600 - np.deg2rad(PHA0 - lag))
new = np.array(ts, np.float32)
new[:, 0:2, :, 0] = (np.sqrt(G / H_FLAT) * eta1)[:, None, None]
new[:, 0:2, :, 1] = 0.0
new[:, 2:4, :, 0] = (np.sqrt(G / H_FLAT) * eta2)[:, None, None]
new[:, 2:4, :, 1] = 0.0
ds = nc.Dataset(os.path.join(OUT, "uv3D.th.nc"), "w", format="NETCDF4")
for d, n in [("nComponents", 2), ("nLevels", nz), ("nOpenBndNodes", 4), ("time", tt.size), ("one", 1)]:
    ds.createDimension(d, n)
v = ds.createVariable("time_step", "f4", ("one",)); v[:] = step
v = ds.createVariable("time_series", "f4", ("time", "nOpenBndNodes", "nLevels", "nComponents")); v[:] = new
v = ds.createVariable("time", "f4", ("time",)); v[:] = tt
ds.close()

p = os.path.join(OUT, "param.nml"); s = open(p).read()
s = re.sub(r"(\s*rnday\s*=\s*)([0-9.]+)", r"\g<1>8.0", s, count=1)
open(p, "w").write(s)
print("已生成 %s（rnday=8 天）" % OUT)
