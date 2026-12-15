#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""68_make_2dv_openbc2.py —— 行波式双开边界（修正 eta_ext=0 造成的正压驻波）

问题：浅端 iettype=2、eth=0 等于给正压潮设了水位节点 → 两端之间形成驻波，
      内潮被就地激发，相位被锁死（相位跨度仅 4°）。
修法：浅端改成 iettype=3 的 M2 谐波，振幅按长波浅化 H^(-1/4)、
      相位按 ∫dx/sqrt(gH) 滞后；uv3D.th.nc 浅端流速同步给 sqrt(g/H)*eta。
"""
import os, re, shutil, numpy as np
import netCDF4 as nc

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
SRC = os.path.join(PROJ, "schism_2dv_openbc")
OUT = os.path.join(PROJ, "schism_2dv_openbc2")
OM = 1.405189028e-04
A_DEEP, PHA_DEEP = 0.335667, 73.0834130
G = 9.81

os.makedirs(OUT, exist_ok=True)
for fn in ["hgrid.gr3", "hgrid.ll", "vgrid.in", "ts.ic", "drag.gr3", "diffmin.gr3",
           "diffmax.gr3", "tvd.prop", "elev_nudge.gr3", "uv_nudge.gr3", "param.nml"]:
    shutil.copy2(os.path.join(SRC, fn), os.path.join(OUT, fn))

# ---- 边界水深与传播相位 ----
L = open(os.path.join(OUT, "hgrid.gr3")).read().split("\n")
ne, nn = map(int, L[1].split()); nx = nn // 2
dep = np.array([float(L[2 + i].split()[3]) for i in range(nn)])
H_deep, H_sh = dep[250], dep[0]          # 节点 251 / 1（列号 0-based）
x_km = np.arange(nx) * 1.0
H_col = dep[:nx]
c = np.sqrt(G * H_col)
dt_travel = np.sum(1.0 / c[:-1] * 1000.0)             # s
lag = OM * dt_travel                                   # rad
A_sh = A_DEEP * (H_deep / H_sh) ** 0.25               # 长波浅化
PHA_sh = PHA_DEEP - np.degrees(lag)
print("H_deep %.0f m, H_shallow %.0f m；行进时滞 %.1f min（%.1f°）；浅端 A=%.4f m, pha=%.2f°"
      % (H_deep, H_sh, dt_travel / 60, np.degrees(lag), A_sh, PHA_sh))

# ---- bctides ----
bt = open(os.path.join(SRC, "bctides.in")).read().rstrip().split("\n")
head = bt[:7]
new_bt = head + ["2 nope",
                 "2 3 4 0 0 ! deep end: incident M2 + Flather",
                 "m2", "%.6f %.7f" % (A_DEEP, PHA_DEEP), "%.6f %.7f" % (A_DEEP, PHA_DEEP),
                 "2 3 4 0 0 ! shallow end: transmitted M2 + Flather",
                 "m2", "%.6f %.7f" % (A_sh, PHA_sh), "%.6f %.7f" % (A_sh, PHA_sh)]
open(os.path.join(OUT, "bctides.in"), "w").write("\n".join(new_bt) + "\n")

# ---- uv3D.th.nc：浅端节点补一致的 u ----
src = nc.Dataset(os.path.join(SRC, "uv3D.th.nc"))
ts = np.array(src.variables["time_series"][:]); tt = np.array(src.variables["time"][:])
step = float(src.variables["time_step"][0]); nz = ts.shape[2]
src.close()
nt = tt.size
eta_sh = A_sh * np.cos(OM * tt * 3600.0 - np.deg2rad(PHA_sh))
u_sh = np.sqrt(G / H_sh) * eta_sh
new = np.array(ts, np.float32)
new[:, 2:, :, 0] = u_sh[:, None, None]
new[:, 2:, :, 1] = 0.0
ds = nc.Dataset(os.path.join(OUT, "uv3D.th.nc"), "w", format="NETCDF4")
for d, n in [("nComponents", 2), ("nLevels", nz), ("nOpenBndNodes", 4), ("time", nt), ("one", 1)]:
    ds.createDimension(d, n)
v = ds.createVariable("time_step", "f4", ("one",)); v[:] = step
v = ds.createVariable("time_series", "f4", ("time", "nOpenBndNodes", "nLevels", "nComponents")); v[:] = new
v = ds.createVariable("time", "f4", ("time",)); v[:] = tt
ds.close()

# 4 天先测
p = os.path.join(OUT, "param.nml")
s = open(p).read(); s = re.sub(r"(\s*rnday\s*=\s*)([0-9.]+)", r"\g<1>4.0", s, count=1)
open(p, "w").write(s)
print("已生成 %s（rnday=4 天，先验证相位是否随 x 变化）" % OUT)
