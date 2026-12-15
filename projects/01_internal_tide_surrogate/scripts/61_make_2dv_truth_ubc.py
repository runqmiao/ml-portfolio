#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
61_make_2dv_truth_ubc.py
修 u_bc 的算例 schism_2dv_truth_ubc/：
  原算例用 H_bc = max(H) = 2750 m 算 Flather 的 u_bc，但开放边界在浅端（H ≈ 560 m），
  导致 u_bc 只有物理一致值的 45%（sqrt(560/2750)=0.451），正是"边界只透射约 51%"的来源。
  本脚本保留 1.5× M2 强迫与两端海绵层，只把 u_bc 改成 sqrt(g/H_boundary)*η（逐节点用边界水深）。
用法：~/anaconda3/envs/pyschism/bin/python scripts/61_make_2dv_truth_ubc.py
"""
import os, shutil, numpy as np, netCDF4 as nc

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
SRC = os.path.join(PROJ, "schism_2dv_truth_sponge")   # 已含 nudge 文件与 1.5× 强迫
OUT = os.path.join(PROJ, "schism_2dv_truth_ubc")
A = 0.223778 * 1.5
OM = 1.405189028e-04
PHA = 73.0834130
RNDAY = 12.0

os.makedirs(OUT, exist_ok=True)
for fn in ["hgrid.gr3", "hgrid.ll", "vgrid.in", "ts.ic", "drag.gr3", "diffmin.gr3",
           "diffmax.gr3", "tvd.prop", "param.nml", "bctides.in",
           "elev_nudge.gr3", "uv_nudge.gr3"]:
    shutil.copy2(os.path.join(SRC, fn), os.path.join(OUT, fn))

# 开放边界节点 = 每排第一列（row0 第1个、row1 第1个），取节点水深
lines = open(os.path.join(OUT, "hgrid.gr3")).read().split("\n")
ne, nn = map(int, lines[1].split()); nx = nn // 2
H_bnd = np.array([float(lines[2 + j * nx].split()[3]) for j in range(2)])

old = nc.Dataset(os.path.join(SRC, "uv3D.th.nc"))
tt = np.array(old.variables["time"][:]).astype(float)
step = float(old.variables["time_step"].getValue())
nl = old.dimensions["nLevels"].size
nt = tt.size
old.close()

eta = A * np.cos(OM * tt[:, None] - np.deg2rad(PHA))            # (nt, 2)
u = np.sqrt(9.81 / H_bnd)[None, :] * eta                        # (nt, 2)
us = np.repeat(u[:, :, None], nl, axis=2)                       # (nt, 2, nl)

o = nc.Dataset(os.path.join(OUT, "uv3D.th.nc"), "w", format="NETCDF3_64BIT_OFFSET")
o.createDimension("nComponents", 2); o.createDimension("nLevels", nl)
o.createDimension("nOpenBndNodes", 2); o.createDimension("time", nt)
v = o.createVariable("time_step", "f4"); v.assignValue(np.float32(step))
v = o.createVariable("time_series", "f4", ("time", "nOpenBndNodes", "nLevels", "nComponents"))
v[:, :, :, 0] = us.astype(np.float32); v[:, :, :, 1] = 0.0; v.units = "m/s"
o.createVariable("time", "f4", ("time",))[:] = tt.astype(np.float32)
o.close()

print("边界水深 %.1f / %.1f m" % (H_bnd[0], H_bnd[1]))
print("u_bc 峰值 %.4f m/s（原算例 %.4f m/s，比值 %.2f）"
      % (np.abs(u).max(), np.sqrt(9.81 / 2750.0) * A, np.sqrt(2750.0 / H_bnd[0])))
print("已生成", OUT)
