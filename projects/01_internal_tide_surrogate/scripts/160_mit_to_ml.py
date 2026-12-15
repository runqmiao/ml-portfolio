#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""160_mit_to_ml.py —— 把 MITgcm 断面算例转成与 schism_2dv_* 同格式的 ML 数据集。

输入：../mitgcm-slope/sec_<S>/{U.*.data, bathy.bin, delXvar, data}
输出：data/ml/mitgcm_<S>.npz  键 u(T,nx,nz) t(天) x_km(nx) H(nx) z(1,nx,nz 负 z 坐标)

用法：python 160_mit_to_ml.py            # 全部
     python 160_mit_to_ml.py T1 S5      # 指定
"""
import os, sys, glob, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
MIT = os.path.join(os.path.dirname(PROJ), "mitgcm-slope")
OUT = os.path.join(PROJ, "data", "ml")
NX, NZ = 83, 200


def read_data(path, key):
    txt = open(path).read()
    m = re.search(key + r"\s*=\s*([-\d.Ee+]+)", txt)
    return float(m.group(1)) if m else None


def convert(sec):
    d = os.path.join(MIT, "sec_" + sec)
    bathy = np.fromfile(os.path.join(d, "bathy.bin"), dtype=">f8")
    dx = np.fromfile(os.path.join(d, "delXvar"), dtype=">f8")
    H = -bathy
    x_km = (np.cumsum(dx) - 0.5 * dx) / 1000.0
    dz = (H.max() + 20.0) / NZ
    zz = -dz * (np.arange(NZ) + 0.5)           # 负 z 坐标，k=0 是海表

    files = sorted(glob.glob(os.path.join(d, "U.*.data")))
    steps = [int(os.path.basename(f).split(".")[1]) for f in files]
    dt = read_data(os.path.join(d, "data"), "deltaT") or 10.0
    u = np.empty((len(files), NX, NZ), "f4")
    for j, f in enumerate(files):
        u[j] = np.fromfile(f, dtype=">f8").reshape(NZ, NX).T.astype("f4")
    t = np.array(steps) * dt / 86400.0

    z = np.broadcast_to(zz[None, None, :], (1, NX, NZ)).copy()
    out = os.path.join(OUT, "mitgcm_%s.npz" % sec)
    np.savez_compressed(out, u=u, t=t, x_km=x_km, H=H, z=z,
                        bathy=bathy, delX=dx, dz=dz)
    print("  %-10s 帧%3d  nx=%d nz=%d  H %.0f→%.0f  长 %.0f km  max|u| %.2f  %.1f MB"
          % (sec, len(files), NX, NZ, H.max(), H.min(), x_km[-1],
             np.abs(u).max(), os.path.getsize(out) / 1e6))


def main():
    secs = sys.argv[1:] or sorted(
        os.path.basename(p)[4:] for p in glob.glob(os.path.join(MIT, "sec_*"))
        if os.path.isdir(p) and glob.glob(os.path.join(p, "U.*.data")))
    print("转换 %d 条断面 → %s" % (len(secs), OUT))
    for s in secs:
        convert(s)
    print("完成")


if __name__ == "__main__":
    main()