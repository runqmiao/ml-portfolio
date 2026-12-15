#!/usr/bin/env python3
"""140_export_variants.py —— 把 r09 地形变体导出为 data/ml 标准格式。

与 137 相同，只是把 CASE 参数化，用于批量导出 v1/v3/v4/v5/v6。

用法：python 140_export_variants.py v1 v3 v4 v5 v6
"""
import os, glob, sys
import numpy as np
import h5py

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)


def idx(path):
    return int(os.path.basename(path).split("_")[-1].split(".")[0])


def read_var(case, prefix, key):
    fs = sorted(glob.glob(os.path.join(case, "outputs", prefix + "_*.nc")), key=idx)
    frames = []
    for f in fs:
        with h5py.File(f, "r") as h:
            a = np.array(h[key])
        if a.shape[0] == 0:
            continue
        frames.append((idx(f), a[0]))
    return frames


def export(v):
    case = os.path.join(PROJ, "schism_2dv_%s" % v)
    out = os.path.join(PROJ, "data", "ml", "schism_2dv_%s.npz" % v)

    L = open(os.path.join(case, "hgrid.gr3")).read().split("\n")
    ne, nnode = (int(x) for x in L[1].split())
    nx = nnode // 2
    lon = np.array([float(L[2 + i].split()[1]) for i in range(nx)])
    lat = np.array([float(L[2 + i].split()[2]) for i in range(nx)])
    H = np.array([float(L[2 + i].split()[3]) for i in range(nx)])
    dl = np.diff(lon) * np.pi / 180 * np.cos(np.radians(0.5 * (lat[1:] + lat[:-1]))) * 6371.0
    dt = np.diff(lat) * np.pi / 180 * 6371.0
    x_km = np.concatenate([[0], np.cumsum(np.hypot(dl, dt))])

    vel = dict(read_var(case, "horizontalVelX", "horizontalVelX"))
    zco = dict(read_var(case, "zCoordinates", "zCoordinates"))
    ele = dict(read_var(case, "out2d", "elevation"))
    T = sorted(set(vel) & set(zco) & set(ele))
    if not T:
        print("  %s: 无有效帧，跳过" % v); return
    nlay = vel[T[0]].shape[-1]

    u = np.stack([vel[i][:nx, :].astype("f4") for i in T])
    zg = np.stack([zco[i][:nx, :].astype("f4") for i in T])
    el = np.stack([ele[i][:nx].astype("f4") for i in T])
    z = np.maximum(-zg, 0.0).astype("f4")
    t = np.array(T, dtype="f8") * 1.5 / 24.0

    np.savez(out, u=u, z=z, elev=el, t=t, x_km=x_km.astype("f8"),
             H=H.astype("f8"), nx=np.int64(nx), nz=np.int64(nlay))
    print("  %s: %d 帧  u%s  |u|max %.3f  H %.0f→%.0f  t %.2f→%.2f 天"
          % (v, len(T), u.shape, np.abs(u).max(), H[0], H[-1], t[0], t[-1]))


if __name__ == "__main__":
    vs = sys.argv[1:] or ["v1", "v3", "v4", "v5", "v6"]
    for v in vs:
        export(v)
