# -*- coding: utf-8 -*-
"""90_export_dataset.py —— 把 2DV 算例导出成 ML 数据集（npz）。

用法：90_export_dataset.py <算例名> [<算例名2> ...]
输出：data/ml/<算例名>.npz
     u    (T, nx, nz) float32  沿断面速度 m/s（第 0 层贴底，无滑移=0）
     z    (T, nx, nz) float32  各层界面距底高度 m
     elev (T, nx)     float32  水面起伏 m
     t    (T,)        float64  时间（天）
     x_km (nx,)  H (nx,)  nx/nz
"""
import os, sys, glob, numpy as np

try:                      # 优先 netCDF4
    import netCDF4 as nc
    def _open(f):
        return nc.Dataset(f)
except ImportError:       # 退到 h5py（SCHISM 的 schout 是 HDF5）
    import h5py

    class _Wrap:
        def __init__(self, f):
            self._f = h5py.File(f, "r")
            self.variables = self._f
        def close(self):
            self._f.close()

    def _open(f):
        return _Wrap(f)

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
OUT = os.path.join(PROJ, "data", "ml"); os.makedirs(OUT, exist_ok=True)


def read_case(case):
    cd = os.path.join(PROJ, case); outd = os.path.join(cd, "outputs")
    L = open(os.path.join(cd, "hgrid.gr3")).read().split("\n")
    nn = int(L[1].split()[1]); nx = nn // 2
    h = np.array([float(L[2 + i].split()[3]) for i in range(nx)])
    lon = np.array([float(L[2 + i].split()[1]) for i in range(nx)])
    lat = np.array([float(L[2 + i].split()[2]) for i in range(nx)])
    dl = np.diff(lon) * np.pi / 180 * np.cos(np.radians(0.5 * (lat[1:] + lat[:-1]))) * 6371.0
    dt = np.diff(lat) * np.pi / 180 * 6371.0
    xs = np.concatenate([[0], np.cumsum(np.hypot(dl, dt))])

    ts, uu, zz, ee = [], [], [], []
    for f in sorted(glob.glob(os.path.join(outd, "schout_*.nc"))):
        try:
            d = _open(f)
            if d.variables["time"].shape[0] < 1:
                d.close(); continue
            ts.append(float(d.variables["time"][0]))
            uu.append(np.array(d.variables["hvel"][0, :nx, :, 0]).astype("f4"))
            zz.append(np.array(d.variables["zcor"][0, :nx, :]).astype("f4"))
            ee.append(np.array(d.variables["elev"][0, :nx]).astype("f4"))
            d.close()
        except Exception:
            pass
    t = np.array(ts) / 86400.0
    o = np.argsort(t)
    return (np.array(uu)[o], np.array(zz)[o], np.array(ee)[o], t[o], xs, h)


for case in sys.argv[1:]:
    u, z, e, t, xs, h = read_case(case)
    p = os.path.join(OUT, case + ".npz")
    np.savez_compressed(p, u=u, z=z, elev=e, t=t, x_km=xs, H=h,
                        nx=u.shape[1], nz=u.shape[2])
    print("%-28s T=%d nx=%d nz=%d  时间 %.2f–%.2f d  u范围 %.4f–%.4f m/s"
          % (case, u.shape[0], u.shape[1], u.shape[2], t[0], t[-1], np.nanmin(u), np.nanmax(u)))
