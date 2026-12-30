# -*- coding: utf-8 -*-
"""193_export_r11_ml.py —— 把 schism_2dv_r11 导出为 data/ml 标准格式（沿断面投影）。

与 137_export_r09_ml.py 的区别：
  - 137 直接存 horizontalVelX（东向），不是沿断面速度（见 docs/12 §4f）；
    这里读 horizontalVelX + horizontalVelY，按断面走向投影 u_s = vx·cosθ + vy·sinθ
  - 时间：nspool=720, dt=5 s → 1 h / 帧，帧号 i 对应 t = i/24 天
  - 同时把 r11 的 u_s 另存一份（不覆盖 137 的 r09 npz）

输出：data/ml/schism_2dv_r11.npz
  u    (T, nx, nz)  沿断面速度 m/s（深→浅为正，层 0 贴底）
  z    (T, nx, nz)  水面以下深度 m（k=0 贴底）
  elev (T, nx)      水面起伏 m
  t    (T,)         时间 天
  x_km (nx,)  H (nx,)  nx  nz
  ux_hat uy_hat     断面走向单位向量（东，北）
"""
import os, glob
import numpy as np
import h5py

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.environ.get("CELT_DATA_ROOT",
                     "/Users/miaorunqiao/mrq/mrqq/haixing/Linear_Internal_Wave_model/new/celt-residual-nn")
CASE = os.path.join(NEW, "schism_2dv_r11")
OUT = os.path.join(NEW, "data", "ml", "schism_2dv_r11.npz")
DT_OUT = 720 * 5.0        # nspool*dt = 3600 s


def idx(path):
    return int(os.path.basename(path).split("_")[-1].split(".")[0])


def read_frames(prefix, key):
    fs = sorted(glob.glob(os.path.join(CASE, "outputs", prefix + "_*.nc")), key=idx)
    out = {}
    for f in fs:
        with h5py.File(f, "r") as h:
            a = np.array(h[key])
        if a.shape[0] == 0:
            continue
        out[idx(f)] = a[0]
    return out


def main():
    L = open(os.path.join(CASE, "hgrid.gr3")).read().split("\n")
    ne, np_ = (int(v) for v in L[1].split()[:2])
    nx = np_ // 2
    lon = np.array([float(L[2 + i].split()[1]) for i in range(nx)])
    lat = np.array([float(L[2 + i].split()[2]) for i in range(nx)])
    H = np.array([float(L[2 + i].split()[3]) for i in range(nx)])
    dl = np.diff(lon) * np.pi / 180 * np.cos(np.radians(0.5 * (lat[1:] + lat[:-1]))) * 6371.0
    dn = np.diff(lat) * np.pi / 180 * 6371.0
    x_km = np.concatenate([[0], np.cumsum(np.hypot(dl, dn))])

    dE = (lon[-1] - lon[0]) * np.cos(np.radians(0.5 * (lat[0] + lat[-1])))
    dN = lat[-1] - lat[0]
    theta = np.arctan2(dN, dE)
    ux_hat, uy_hat = float(np.cos(theta)), float(np.sin(theta))

    vx = read_frames("horizontalVelX", "horizontalVelX")
    vy = read_frames("horizontalVelY", "horizontalVelY")
    zc = read_frames("zCoordinates", "zCoordinates")
    el = read_frames("out2d", "elevation")
    T = sorted(set(vx) & set(vy) & set(zc) & set(el))
    print("帧数 %d  文件范围 %d..%d" % (len(T), T[0], T[-1]))

    lay = vx[T[0]].shape[-1]
    u = np.stack([(vx[i][:nx] * ux_hat + vy[i][:nx] * uy_hat).astype("f4") for i in T])
    z = np.stack([np.maximum(-zc[i][:nx], 0.0).astype("f4") for i in T])
    e = np.stack([np.asarray(el[i][:nx], "f4") for i in T])
    t = np.array(T, dtype="f8") * DT_OUT / 86400.0

    np.savez(OUT, u=u, z=z, elev=e, t=t, x_km=x_km.astype("f8"), H=H.astype("f8"),
             nx=np.int64(nx), nz=np.int64(lay), ux_hat=ux_hat, uy_hat=uy_hat)
    print("已写", OUT)
    print("  u", u.shape, " max %.3f" % np.abs(u).max())
    print("  elev 范围 %.4f → %.4f" % (e.min(), e.max()))
    print("  t %.3f → %.3f 天" % (t[0], t[-1]))


if __name__ == "__main__":
    main()