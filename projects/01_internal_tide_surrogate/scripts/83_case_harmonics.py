# -*- coding: utf-8 -*-
"""83_case_harmonics.py —— 任意 2DV 算例的 M2/K1 一次谐波 + 二次谐波分析。

用法：83_case_harmonics.py <算例> <一次角频率> [标签]
输出：results/harm_<算例>.npz
"""
import os, sys, glob, numpy as np, netCDF4 as nc

CASE = sys.argv[1]; OM = float(sys.argv[2])
HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
CD = os.path.join(PROJ, CASE); OUTD = os.path.join(CD, "outputs")
WIN = 5.0

L = open(os.path.join(CD, "hgrid.gr3")).read().split("\n")
ne, nn = map(int, L[1].split()); nx = nn // 2
h = np.array([float(L[2+i].split()[3]) for i in range(nx)])
# 断面距离按网格实际经纬度累加（ics=2 球面），不再用硬编码总长度
_lon = np.array([float(L[2+i].split()[1]) for i in range(nx)])
_lat = np.array([float(L[2+i].split()[2]) for i in range(nx)])
_dlon = np.diff(_lon) * np.pi / 180 * np.cos(np.radians(0.5*(_lat[1:]+_lat[:-1]))) * 6371.0
_dlat = np.diff(_lat) * np.pi / 180 * 6371.0
xs = np.concatenate([[0], np.cumsum(np.hypot(_dlon, _dlat))])

ts, ele, uu, zc = [], [], [], []
for f in sorted(glob.glob(os.path.join(OUTD, "schout_*.nc"))):
    try:
        d = nc.Dataset(f)
        if d.variables["time"].shape[0] < 1: d.close(); continue
        ts.append(float(d.variables["time"][0]))
        ele.append(np.array(d.variables["elev"][0]).astype(float))
        uu.append(np.array(d.variables["hvel"][0, :, :, 0]).astype(float))
        zc.append(np.array(d.variables["zcor"][0]).astype(float))
        d.close()
    except Exception: pass
t = np.array(ts)/86400.0
ele, uu, zc = np.array(ele)[:, :nx], np.array(uu)[:, :nx, :], np.array(zc)[:, :nx, :]
o = np.argsort(t); t, ele, uu, zc = t[o], ele[o], uu[o], zc[o]
dz = np.diff(np.concatenate([(-h)[None,:,None]*np.ones((t.size,1,1)), zc], axis=2), axis=2)
H = dz.sum(2); ubt = (uu*dz).sum(2)/H; ubc = uu - ubt[:,:,None]
sel = t >= (t[-1]-WIN); tt = t[sel]*86400.0

def fit(Y, om):
    A = np.stack([np.ones_like(tt), np.cos(om*tt), np.sin(om*tt)], 1)
    P = np.linalg.pinv(A); co = P @ Y[sel].reshape(sel.sum(), -1)
    return np.hypot(co[1], co[2]).reshape(Y.shape[1:]), np.arctan2(co[2], co[1]).reshape(Y.shape[1:])

a1, p1 = fit(ubc, OM); a2, p2 = fit(ubc, 2*OM); ae, pe = fit(ele, OM)
# 近底：最低 60 m 内的最大值
hgt = H[:, :, None] - (zc - (-h)[None,:,None])
nb = ubc[:, :, 0]        # 贴底那一层（层厚随水深变化，按层号取最稳）
a1nb, p1nb = fit(nb, OM); a2nb, p2nb = fit(nb, 2*OM)
ratio = a2nb / np.maximum(a1nb, 1e-6)
lock = np.cos(2*p1nb - p2nb)

np.savez(os.path.join(PROJ, "results", "harm_%s.npz" % CASE),
         x_km=xs, H=h, a1_nb=a1nb, a2_nb=a2nb, ratio=ratio, lock=lock,
         a1=a1, a2=a2, ae=ae, t=t)
k = int(np.argmax(ratio))
print("%-26s 近底二次/一次 最大 %.2f @%.0f km；中位 %.3f；相位锁中位 %.2f；水面一次 %.2f m"
      % (CASE, ratio[k], xs[k], np.nanmedian(ratio), np.nanmedian(lock), np.nanmedian(ae)))
