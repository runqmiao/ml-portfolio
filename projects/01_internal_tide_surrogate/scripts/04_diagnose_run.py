#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
04_diagnose_run.py —— 对 schism_2dv 算例做收敛性体检
逐帧计算：表层/底层最大流速、全域平均水位、TJ-A1 点水位、末帧沿断面表层流速
输出：schism_2dv/诊断_收敛性.npz（供 05_plot_diag.py 画图）
运行环境：~/anaconda3/envs/pyschism/bin/python（需 netCDF4）
"""
import os
import re
import glob
import numpy as np
import netCDF4 as nc

CASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "schism_2dv")
OUT = os.path.join(CASE, "outputs")

# ---- 节点坐标与水深（只读 hgrid 前 1002 行节点）----
lines = open(os.path.join(CASE, "hgrid.gr3")).read().splitlines()
nid, lon, lat, dep = [], [], [], []
for ln in lines[2:2 + 1002]:
    p = ln.split()
    nid.append(int(p[0])); lon.append(float(p[1])); lat.append(float(p[2])); dep.append(float(p[3]))
lon, lat, dep = np.array(lon), np.array(lat), np.array(dep)
s = np.hypot((lon - 116.0) * np.cos(np.deg2rad(20.2)) * 111.32, (lat - 20.5) * 111.32)
SJ = 151.76  # TJ-A1 沿断面位置 km
IDX_TJ = int(np.argmin(np.abs(s - SJ)))

files = sorted(glob.glob(os.path.join(OUT, "schout_000000_*.nc")),
               key=lambda p: int(re.search(r"_(\d+)\.nc$", p).group(1)))
t, us_max, ub_max, e_mean, e_min, e_max, eta_tj = [], [], [], [], [], [], []
f_last = None
for f in files:
    k = int(re.search(r"_(\d+)\.nc$", f).group(1))
    try:
        ds = nc.Dataset(f)
        if ds.dimensions["time"].size == 0:
            ds.close(); continue
        tt = float(ds.variables["time"][0])
        e = ds.variables["elev"][0].filled(np.nan)
        h = ds.variables["hvel"][0].filled(np.nan)   # (node, layer, 2)，层序 0=海底 … -1=海面
        ds.close()
    except Exception:
        try: ds.close()
        except Exception: pass
        continue
    u = np.hypot(h[..., 0], h[..., 1])
    f_last = f
    t.append(tt); us_max.append(np.nanmax(u[:, -1])); ub_max.append(np.nanmax(u[:, 0]))
    e_mean.append(np.nanmean(e)); e_min.append(np.nanmin(e)); e_max.append(np.nanmax(e))
    eta_tj.append(e[IDX_TJ])

t = np.array(t) / 86400
res = dict(t=t, us_max=np.array(us_max), ub_max=np.array(ub_max), e_mean=np.array(e_mean),
           e_min=np.array(e_min), e_max=np.array(e_max), eta_tj=np.array(eta_tj),
           s=s, dep=dep, idx_tj=IDX_TJ)

# 末帧沿断面表层流速
ds = nc.Dataset(f_last)
h = ds.variables["hvel"][0].filled(np.nan)
res["u_surf_prof"] = np.hypot(h[..., 0], h[..., 1])[:, -1]
res["u_bot_prof"] = np.hypot(h[..., 0], h[..., 1])[:, 0]
res["eta_last"] = ds.variables["elev"][0].filled(np.nan)
ds.close()

np.savez(os.path.join(CASE, "诊断_收敛性.npz"), **res)
print("帧数 %d, 覆盖 %.2f–%.2f 天" % (len(t), t.min(), t.max()))
m_head, m_tail = t < t[-1] * 0.25, t > t[-1] * 0.75
print("表层|u| 前 1/4 均值 %.3f → 末 1/4 均值 %.3f，全程峰 %.3f @ %.2f 天"
      % (res["us_max"][m_head].mean(), res["us_max"][m_tail].mean(),
         res["us_max"].max(), t[res["us_max"].argmax()]))
print("底层|u| 峰值 %.3f；全域平均水位 前 1/4 %.3f → 末 1/4 %.3f，极值 %.3f / %.3f"
      % (res["ub_max"].max(), res["e_mean"][m_head].mean(), res["e_mean"][m_tail].mean(),
         res["e_mean"].min(), res["e_mean"].max()))
print("TJ-A1(节点 %d) 末 1/4 段水位振幅 %.3f m，均值 %.3f m"
      % (IDX_TJ, np.nanmax(res["eta_tj"][m_tail]) - np.nanmin(res["eta_tj"][m_tail]),
         np.nanmean(res["eta_tj"][m_tail])))
print("末帧表层|u| 沿断面峰 %.3f @ %.0f km" % (np.nanmax(res["u_surf_prof"]),
                                              s[np.nanargmax(res["u_surf_prof"])]))
