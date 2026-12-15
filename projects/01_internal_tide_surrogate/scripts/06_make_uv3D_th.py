#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
06_make_uv3D_th.py —— 生成 Flather 边界所需的 uv3D.th.nc（流速边界值全 0）
Flather 公式：u = u_bc + sqrt(g/H)(η_bc − η_model)
u_bc = 0 时，边界只保留辐射项，能量可以出流 —— 这正是断面算例需要的。
运行：~/anaconda3/envs/pyschism/bin/python scripts/06_make_uv3D_th.py [天数]
"""
import os
import sys
import numpy as np
import netCDF4 as nc

CASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "schism_2dv")
DAYS = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
NOBN, NLEV, DT = 2, 50, 3600.0
NT = int(np.ceil(DAYS * 86400 / DT)) + 2

path = os.path.join(CASE, "uv3D.th.nc")
ds = nc.Dataset(path, "w", format="NETCDF3_64BIT_OFFSET")
ds.createDimension("nComponents", 2)
ds.createDimension("nLevels", NLEV)
ds.createDimension("nOpenBndNodes", NOBN)
ds.createDimension("time", NT)

v = ds.createVariable("time_step", "f4")   # SCHISM 为 double 编译(rkind=8)
v.assignValue(np.float32(DT))

# 用经典 CDF 格式：netcdf-fortran 与 python 的维度顺序一致，
# 直接按 SCHISM 期望的 (nComponents, nLevels, nOpenBndNodes, time) 声明。
# 本机 netCDF4-python 写出的维度顺序，netcdf-fortran 读入时是反的：
# 声明 (time, nOpenBndNodes, nLevels, nComponents)，Fortran 才得到
# SCHISM 期望的 (nComponents, nLevels, nOpenBndNodes, time)。
v = ds.createVariable("time_series", "f4",
                      ("time", "nOpenBndNodes", "nLevels", "nComponents"))
v[:, :, :, :] = 0.0
v.units = "m/s"

v = ds.createVariable("time", "f4", ("time",))
v[:] = np.arange(NT, dtype=np.float32) * DT
v.units = "seconds since start"

ds.close()
print("已生成 %s：components=2 levels=%d nodes=%d time=%d frames (%.1f 天)"
      % (path, NLEV, NOBN, NT, DAYS))
