# -*- coding: utf-8 -*-
"""91_export_ugrid.py —— 导出 UGRID 分离输出（horizontalVelX_*.nc 等）为 ML 数据集。

与 90_export_dataset.py 的区别：90 读合并的 schout_*.nc；本脚本读
arm64 原生 pschism 输出的分变量文件。2DV 断面的节点排列为
[底部 251 个 | 顶部 251 个]，取底部节点。

用法：
    91_export_ugrid.py <算例名> [<算例名2> ...]

输出：data/ml/<算例名>.npz
    u    (T, nx, nz) float32  沿断面速度 m/s
    z    (T, nx, nz) float32  各层距底高度 m
    elev (T, nx)     float32  水面起伏 m
    t    (T,)        float64  时间（天）
    x_km (nx,)  H (nx,)  nx/nz
    theta_deg     断面方位角（用于速度投影）
"""
import os, sys, re, glob
import numpy as np
import h5py

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
OUT = os.path.join(PROJ, "data", "ml"); os.makedirs(OUT, exist_ok=True)


def _idx(path):
    m = re.search(r"_(\d+)\.nc$", path)
    return int(m.group(1)) if m else -1


def read_case_ugrid(case):
    cd = os.path.join(PROJ, case); outd = os.path.join(cd, "outputs")

    # ---- 几何：底部节点（前一半）----
    L = open(os.path.join(cd, "hgrid.gr3")).read().split("\n")
    nn = int(L[1].split()[1]); nx = nn // 2
    lon = np.array([float(L[2 + i].split()[1]) for i in range(nx)])
    lat = np.array([float(L[2 + i].split()[2]) for i in range(nx)])
    h = np.array([float(L[2 + i].split()[3]) for i in range(nx)])
    dl = np.diff(lon) * np.pi / 180 * np.cos(np.radians(0.5 * (lat[1:] + lat[:-1]))) * 6371.0
    dt = np.diff(lat) * np.pi / 180 * 6371.0
    xs = np.concatenate([[0], np.cumsum(np.hypot(dl, dt))])
    # 断面方位角（取首尾连线）
    dxe = (lon[-1] - lon[0]) * np.cos(np.radians(0.5 * (lat[0] + lat[-1])))
    dye = (lat[-1] - lat[0])
    theta = np.arctan2(dye, dxe)

    def _files(prefix):
        return sorted(glob.glob(os.path.join(outd, prefix + "_*.nc")), key=_idx)

    fx, fy = _files("horizontalVelX"), _files("horizontalVelY")
    fz, f2 = _files("zCoordinates"), _files("out2d")
    n = min(len(fx), len(fy), len(fz), len(f2))

    ts, uu, zz, ee = [], [], [], []
    for i in range(n):
        try:
            dx_ = h5py.File(fx[i], "r"); dy_ = h5py.File(fy[i], "r")
            dz_ = h5py.File(fz[i], "r"); d2_ = h5py.File(f2[i], "r")
            t = float(dx_["time"][0])
            ux = np.array(dx_["horizontalVelX"][0, :nx, :], dtype="f4")
            uy = np.array(dy_["horizontalVelY"][0, :nx, :], dtype="f4")
            zc = np.array(dz_["zCoordinates"][0, :nx, :], dtype="f4")
            el = np.array(d2_["elevation"][0, :nx], dtype="f4")
            for d_ in (dx_, dy_, dz_, d2_):
                d_.close()
            # 投影到断面方向
            u = ux * np.cos(theta) + uy * np.sin(theta)
            ts.append(t); uu.append(u.astype("f4"))
            zz.append((zc + h[:, None]).astype("f4"))   # 转成距底高度
            ee.append(el)
        except Exception as e:
            print("  跳过 %s: %s" % (os.path.basename(fx[i]), e))
            continue

    if not ts:
        raise RuntimeError("没有读到任何时间步：%s" % outd)
    t = np.array(ts) / 86400.0
    o = np.argsort(t)
    return (np.array(uu)[o], np.array(zz)[o], np.array(ee)[o], t[o],
            xs, h, np.degrees(theta))


for case in sys.argv[1:]:
    u, z, e, t, xs, h, th = read_case_ugrid(case)
    p = os.path.join(OUT, case + ".npz")
    np.savez_compressed(p, u=u, z=z, elev=e, t=t, x_km=xs, H=h,
                        nx=u.shape[1], nz=u.shape[2], theta_deg=th)
    print("%-26s T=%d nx=%d nz=%d  %.2f–%.2f d  u %.4f–%.4f m/s  方位 %.1f°"
          % (case, u.shape[0], u.shape[1], u.shape[2], t[0], t[-1],
             np.nanmin(u), np.nanmax(u), th))
