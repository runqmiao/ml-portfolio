# -*- coding: utf-8 -*-
"""187_export_msacs2_l15.py —— 把 schism_2dv_msacs2_l15（15 天）导出为 data/ml 标准格式。

与 137_export_r09_ml.py 同一套逻辑，只是换算例目录。
MSACS：179 节点 × 2 行 = 358 节点，61 层，240 帧，1.5 h/帧（15 天）。x=0 深端 3847 m，x=251 km 浅端 414 m。

输出键与现有算例一致：
  u    (T, nx, nz)  沿断面速度 m/s（层 0 贴底）
  z    (T, nx, nz)  层界面距底高度 m
  elev (T, nx)      水面起伏 m
  t    (T,)         时间（天）
  x_km (nx,)  H (nx,)  nx  nz

注意：x=0 为深端（3847 m），x=251 km 为浅端（414 m），与 r09 约定一致。

用法：187_export_msacs2_l15.py
"""
import os, glob
import numpy as np
import h5py

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
CASE = os.path.join(PROJ, "schism_2dv_msacs2_l15")
OUT = os.path.join(PROJ, "data", "ml", "schism_2dv_msacs2_l15.npz")


def idx(path):
    return int(os.path.basename(path).split("_")[-1].split(".")[0])


def read_var(prefix, key):
    fs = sorted(glob.glob(os.path.join(CASE, "outputs", prefix + "_*.nc")), key=idx)
    frames = []
    for f in fs:
        with h5py.File(f, "r") as h:
            a = np.array(h[key])
        if a.shape[0] == 0:      # 被 kill 时写了一半
            continue
        frames.append((idx(f), a[0]))
    return frames


def main():
    # 地形与断面距离
    L = open(os.path.join(CASE, "hgrid.gr3")).read().split("\n")
    ne, np_ = (int(v) for v in L[1].split())
    nx = np_ // 2
    lon = np.array([float(L[2 + i].split()[1]) for i in range(nx)])
    lat = np.array([float(L[2 + i].split()[2]) for i in range(nx)])
    H = np.array([float(L[2 + i].split()[3]) for i in range(nx)])
    dl = np.diff(lon) * np.pi / 180 * np.cos(np.radians(0.5 * (lat[1:] + lat[:-1]))) * 6371.0
    dt = np.diff(lat) * np.pi / 180 * 6371.0
    x_km = np.concatenate([[0], np.cumsum(np.hypot(dl, dt))])

    vel = read_var("horizontalVelX", "horizontalVelX")
    zco = read_var("zCoordinates", "zCoordinates")
    ele = read_var("out2d", "elevation")
    nlay = vel[0][1].shape[-1]
    print("帧数 %d  节点 %d  层 %d  nx %d" % (len(vel), np_, nlay, nx))

    tset = {i: a for i, a in vel}
    zset = {i: a for i, a in zco}
    eset = {i: a for i, a in ele}
    T = sorted(i for i in tset if i in zset and i in eset)
    print("可用帧 %d  (%d → %d)" % (len(T), T[0], T[-1]))

    u = np.stack([tset[i][:nx, :].astype("f4") for i in T])
    zg = np.stack([zset[i][:nx, :].astype("f4") for i in T])
    el = np.stack([eset[i][:nx].astype("f4") for i in T])
    z = np.maximum(-zg, 0.0).astype("f4")
    t = np.array(T, dtype="f8") * 1.5 / 24.0     # 1.5 h/帧 → 天

    np.savez(OUT, u=u, z=z, elev=el, t=t, x_km=x_km.astype("f8"),
             H=H.astype("f8"), nx=np.int64(nx), nz=np.int64(nlay))
    print("已写", OUT)
    print("  u", u.shape, " max %.3f" % np.abs(u).max())
    print("  z", z.shape, " 范围 %.1f → %.1f" % (z.min(), z.max()))
    print("  elev", el.shape, " 范围 %.4f → %.4f" % (el.min(), el.max()))
    print("  t %.2f → %.2f 天" % (t[0], t[-1]))
    print("  x_km %.2f → %.2f   H %.0f → %.0f" % (x_km[0], x_km[-1], H[0], H[-1]))


if __name__ == "__main__":
    main()
