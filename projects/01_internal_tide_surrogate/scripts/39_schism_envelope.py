#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
39_schism_envelope.py   (pyschism 环境)
在整条断面上把 M2 的斜压振幅与相位解出来（近底 6 层平均 / 表层 1 层），
输出 spatial envelope —— 判断盆内是"驻波"（有节点、跨节点相位跳 180°）
还是"行波"（振幅沿程单调、相位连续）。

输出 synthetic/physics/schism_m2_envelope.npz
"""
import os, glob, re
import numpy as np
from netCDF4 import Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASE = os.path.join(ROOT, "schism_2dv")
OUT = os.path.join(ROOT, "synthetic", "physics")
OM = 1.405189028e-04
T_START = 5.0 * 86400.0

fs = sorted(glob.glob(os.path.join(CASE, "outputs", "schout_*.nc")),
            key=lambda p: int(re.findall(r"_(\d+)\.nc", p)[0]))
d0 = None
for f in fs:
    c = Dataset(f)
    if "hvel" in c.variables:
        d0 = c; break
    c.close()
nnode, nlev = np.array(d0["hvel"][:]).squeeze().shape[:2]
nx = nnode // 2
d0.close()

t, U = [], []
for f in fs:
    d = Dataset(f)
    if "hvel" not in d.variables:
        d.close(); continue
    tr = np.ravel(d["time"][:])
    if tr.size == 0 or float(tr[0]) < T_START:
        d.close(); continue
    hv = np.array(d["hvel"][:]).squeeze()
    d.close()
    t.append(float(tr[0])); U.append(hv[:nx, :, 0])     # 只留 x 向、前 501 个节点
t = np.asarray(t); U = np.asarray(U)                    # (nt, nx, nlev)
print("帧", t.size, "列", U.shape[1], "层", U.shape[2])

ubc = U - U.mean(axis=2, keepdims=True)
A = np.column_stack([np.cos(OM * t), np.sin(OM * t)])


def harm(sig):
    c, *_ = np.linalg.lstsq(A, sig, rcond=None)
    return np.sqrt(c[0] ** 2 + c[1] ** 2), np.degrees(np.arctan2(-c[1], c[0]))


amp_nb, ph_nb = harm(ubc[:, :, :6].mean(axis=2))        # 近底 6 层
amp_sf, ph_sf = harm(ubc[:, :, -1])
DX = 250.0 / (nx - 1)
xm = np.arange(nx) * DX

def find_nodes(x, a):
    idx = []
    for i in range(1, a.size - 1):
        if a[i] < a[i - 1] and a[i] < a[i + 1] and a[i] < 0.4 * a.max():
            idx.append(i)
    return [float(x[i]) for i in idx]

nb_nodes, sf_nodes = find_nodes(xm, amp_nb), find_nodes(xm, amp_sf)
print("近底振幅极小点位置(km):", [round(v, 1) for v in nb_nodes])
print("表层振幅极小点位置(km):", [round(v, 1) for v in sf_nodes])
print("近底振幅 max/min = %.1f ；表层 %.1f" % (amp_nb.max() / max(amp_nb.min(), 1e-9),
                                              amp_sf.max() / max(amp_sf.min(), 1e-9)))
# 相位跨节点跳变
def phase_jump(ph):
    d = np.diff(np.unwrap(np.radians(ph)))
    return float(np.max(np.abs(np.degrees(d))))
print("相位相邻差最大值：近底 %.0f° 表层 %.0f°" % (phase_jump(ph_nb), phase_jump(ph_sf)))
i_tj = int(round(151.8 / DX))
print("TJ 处：近底 %.4f 表层 %.4f" % (amp_nb[i_tj], amp_sf[i_tj]))

np.savez(os.path.join(OUT, "schism_m2_envelope.npz"), xm=xm, amp_nb=amp_nb, ph_nb=ph_nb,
         amp_sf=amp_sf, ph_sf=ph_sf, i_tj=i_tj)
print("->", os.path.join(OUT, "schism_m2_envelope.npz"))
