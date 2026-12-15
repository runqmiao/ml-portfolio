#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
60_make_2dv_truth_amp1.py
由 schism_2dv_truth（M2 ×1.5）派生“1.0 倍强迫”对照算例 schism_2dv_truth_amp1/：
  - bctides.in 与 uv3D.th.nc 的振幅统一除以 1.5（只改振幅，网格/层结/时长全同）
  - 目的：判 M4/M2 = 50% 是物理生成（应随振幅缩放）还是粗网格的数值非线性（两档应近似不变）
用法：~/anaconda3/envs/pyschism/bin/python scripts/60_make_2dv_truth_amp1.py
"""
import os, re, shutil, numpy as np, netCDF4 as nc

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
SRC = os.path.join(PROJ, "schism_2dv_truth")
OUT = os.path.join(PROJ, "schism_2dv_truth_amp1")
SCALE = 1.0 / 1.5
A15 = 0.223778 * 1.5          # 原算例 M2 振幅 0.335667
A10 = 0.223778

os.makedirs(OUT, exist_ok=True)
for fn in ["hgrid.gr3", "hgrid.ll", "vgrid.in", "ts.ic", "drag.gr3",
           "diffmin.gr3", "diffmax.gr3", "tvd.prop", "param.nml"]:
    shutil.copy2(os.path.join(SRC, fn), os.path.join(OUT, fn))

# bctides.in：振幅改回 1.0 倍
src = open(os.path.join(SRC, "bctides.in")).read()
txt = src.replace("%.6f" % A15, "%.6f" % A10)
open(os.path.join(OUT, "bctides.in"), "w").write(txt)
n_new = txt.count("%.6f" % A10)
print("bctides.in：替振幅 %.6f → %.6f，命中 %d 处" % (A15, A10, n_new))

# uv3D.th.nc：u_bc 按同比例缩小
d = nc.Dataset(os.path.join(SRC, "uv3D.th.nc"))
nt = d.dimensions["time"].size
u = np.array(d.variables["time_series"][:]).astype(float) * SCALE
tt = np.array(d.variables["time"][:]).astype(float)
step = float(d.variables["time_step"].getValue())
d.close()
o = nc.Dataset(os.path.join(OUT, "uv3D.th.nc"), "w", format="NETCDF3_64BIT_OFFSET")
o.createDimension("nComponents", 2); o.createDimension("nLevels", u.shape[2])
o.createDimension("nOpenBndNodes", u.shape[1]); o.createDimension("time", nt)
v = o.createVariable("time_step", "f4"); v.assignValue(np.float32(step))
v = o.createVariable("time_series", "f4", ("time", "nOpenBndNodes", "nLevels", "nComponents"))
v[:] = u.astype(np.float32); v.units = "m/s"
o.createVariable("time", "f4", ("time",))[:] = tt.astype(np.float32)
o.close()
print("uv3D.th.nc：幅值 ×%.4f，最大 |u| = %.4f m/s" % (SCALE, np.abs(u[..., 0]).max()))
print("已生成", OUT)
