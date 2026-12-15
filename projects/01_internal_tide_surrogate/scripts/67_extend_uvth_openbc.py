#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""67_extend_uvth_openbc.py —— 给双开边界算例补 uv3D.th.nc 的浅端节点

Flather 边界要求 uv3D.th.nc 的节点数 = 所有 Flather 边界节点数。
原文件只有深端 2 个节点（251, 502）；本脚本按 SCHISM 的边界顺序追加浅端
节点 [1, 252]，其外部流速设为 0（浅端没有入射波，纯吸收）。
"""
import os, numpy as np
import netCDF4 as nc

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASE = os.path.join(PROJ, "schism_2dv_openbc")
SRC = os.path.join(PROJ, "schism_2dv_truth_sponge2", "uv3D.th.nc")
DST = os.path.join(CASE, "uv3D.th.nc")

src = nc.Dataset(SRC)
ts = np.array(src.variables["time_series"][:])          # (nt, 2, nz, 2)
tt = np.array(src.variables["time"][:])
step = float(src.variables["time_step"].getValue())
nz = ts.shape[2]
src.close()

nt = ts.shape[0]
new = np.zeros((nt, 4, nz, 2), np.float32)
new[:, :2] = ts                                          # 深端原样
                                                         # 浅端 2 个节点保持 0

ds = nc.Dataset(DST, "w", format="NETCDF4")
ds.createDimension("nComponents", 2)
ds.createDimension("nLevels", nz)
ds.createDimension("nOpenBndNodes", 4)
ds.createDimension("time", nt)
ds.createDimension("one", 1)
v = ds.createVariable("time_step", "f4", ("one",)); v[:] = step
v = ds.createVariable("time_series", "f4", ("time", "nOpenBndNodes", "nLevels", "nComponents"))
v[:, :, :, :] = new
v = ds.createVariable("time", "f4", ("time",)); v[:] = tt
ds.close()
print("已写 %s：%d 时刻 × 4 节点 × %d 层（浅端填 0）" % (DST, nt, nz))
