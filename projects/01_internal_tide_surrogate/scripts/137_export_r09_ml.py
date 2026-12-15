# -*- coding: utf-8 -*-
"""137_export_r09_ml.py —— 把 schism_2dv_r09 导出为 data/ml 标准格式。

与 90_export_dataset.py 的区别：本算例输出的是 UGRID 分离文件
（horizontalVelX_*.nc / zCoordinates_*.nc / out2d_*.nc），不是合并的 schout_*.nc。

输出键与现有 16 个算例一致：
  u    (T, nx, nz)  沿断面速度 m/s（层 0 贴底）
  z    (T, nx, nz)  层界面距底高度 m
  elev (T, nx)      水面起伏 m
  t    (T,)         时间（天）
  x_km (nx,)  H (nx,)  nx  nz

用法：137_export_r09_ml.py
"""
import os, glob, json
import numpy as np
import h5py

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
CASE = os.path.join(PROJ, "schism_2dv_r09")
OUT = os.path.join(PROJ, "data", "ml", "schism_2dv_r09.npz")


def idx(path):
    return int(os.path.basename(path).split("_")[-1].split(".")[0])


def read_var(prefix, key, nnode, nlay):
    fs = sorted(glob.glob(os.path.join(CASE, "outputs", prefix + "_*.nc")), key=idx)
    frames = []
    for f in fs:
        with h5py.File(f, "r") as h:
            a = np.array(h[key])
        if a.shape[0] == 0:      # 被 kill 时写了一半
            continue
        frames.append((idx(f), a[0]))     # (i, nnode, nlay)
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

    vel = read_var("horizontalVelX", "horizontalVelX", np_, None)
    zco = read_var("zCoordinates", "zCoordinates", np_, None)
    ele = read_var("out2d", "elevation", np_, None)
    nlay = vel[0][1].shape[-1]
    print("帧数 %d  节点 %d  层 %d  nx %d" % (len(vel), np_, nlay, nx))

    # 只保留时间轴一致的前 nx 个底层节点
    tset = {}
    for i, a in vel:
        tset[i] = a
    T = sorted(tset.keys())
    zset = {i: a for i, a in zco}
    eset = {i: a for i, a in ele}
    T = [i for i in T if i in zset and i in eset]
    print("可用帧 %d  (%d → %d)" % (len(T), T[0], T[-1]))

    u = np.stack([tset[i][:nx, :].astype("f4") for i in T])
    zg = np.stack([zset[i][:nx, :].astype("f4") for i in T])   # z 坐标（水面为 0，向下为负）
    el = np.stack([eset[i][:nx].astype("f4") for i in T])
    # 层界面距底高度 = -z（z 自水面向下为负）
    z = np.maximum(-zg, 0.0).astype("f4")
    t = np.array(T, dtype="f8") * 1.5 / 24.0     # 1.5 h/帧 → 天

    np.savez(OUT, u=u, z=z, elev=el, t=t, x_km=x_km.astype("f8"),
             H=H.astype("f8"), nx=np.int64(nx), nz=np.int64(nlay))
    print("已写", OUT)
    print("  u", u.shape, " max %.3f" % np.abs(u).max())
    print("  z", z.shape, " 范围 %.1f → %.1f" % (z.min(), z.max()))
    print("  elev", el.shape, " 范围 %.4f → %.4f" % (el.min(), el.max()))
    print("  t", t[0], "→", t[-1], "天")


if __name__ == "__main__":
    main()
