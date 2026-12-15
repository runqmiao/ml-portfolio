#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""142_run_celt_case.py —— 用纯 Python 版 CELT 跑一个断面。

从 schism_2dv_<case>/hgrid.gr3 取地形，从 new/R_results/R09_results.npz
取层结（同一片海域、同一季节，层结可共用），输出与 R09_results.npz 同格式的 npz。

用法：
    python 142_run_celt_case.py --case r09 --nm 10 --nz 400
"""
import argparse, os
import numpy as np
from scipy.interpolate import interp1d

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
NEW = os.path.dirname(PROJ)
import sys
sys.path.insert(0, HERE)
from celt_py import celt


def read_hgrid(path):
    L = open(path).read().split("\n")
    ne, nn = (int(v) for v in L[1].split())
    nx = nn // 2
    H = np.array([float(L[2 + i].split()[3]) for i in range(nx)])
    lon = np.array([float(L[2 + i].split()[1]) for i in range(nx)])
    lat = np.array([float(L[2 + i].split()[2]) for i in range(nx)])
    dl = np.diff(lon) * np.pi / 180 * np.cos(np.radians(0.5 * (lat[1:] + lat[:-1]))) * 6371.0
    dt = np.diff(lat) * np.pi / 180 * 6371.0
    x_km = np.concatenate([[0], np.cumsum(np.hypot(dl, dt))])
    return H, x_km


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="r09")
    ap.add_argument("--nm", type=int, default=10)
    ap.add_argument("--nz", type=int, default=400)
    ap.add_argument("--b0", type=float, default=0.05)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    H, x_km = read_hgrid(os.path.join(PROJ, "schism_2dv_%s" % args.case, "hgrid.gr3"))
    print("地形 %s：%d 点  H %.0f → %.0f m  全长 %.1f km"
          % (args.case, len(H), H[0], H[-1], x_km[-1]))

    # 层结：从 R09 的 N2 结果里按位置插值（同一海域）
    d = np.load(os.path.join(NEW, "R_results", "R09_results.npz"))
    N2_raw = d["N2_interpolated_values"]        # (2400, 1023)
    z_raw = d["z_out"]
    s_src = np.linspace(0, 1, N2_raw.shape[1])
    s_dst = np.linspace(0, 1, len(H))

    # 深度方向必须与 CELT 内部 Z=linspace(-Hmax,0) 一致：index 0 = 海底，index -1 = 表面
    z_desc = np.linspace(z_raw.max(), z_raw.min(), args.nz)
    # 先沿剖面方向插值（2400 深 × 203 位置），再沿深度插值到新网格
    f_prof = interp1d(s_src, N2_raw, axis=1, bounds_error=False, fill_value="extrapolate")
    N2_at_s = f_prof(s_dst)                       # (2400, 203)
    N2 = np.zeros((len(H), args.nz))
    for i in range(len(H)):
        N2[i] = np.interp(z_desc, z_raw, N2_at_s[:, i])
    N2 = np.clip(N2, 1e-8, None)
    print("层结：%s  范围 %.2e → %.2e s^-2" % (N2.shape, N2.min(), N2.max()))

    Nm = args.nm
    A0 = np.zeros(Nm, complex)
    B0 = np.zeros(Nm, complex)
    if Nm > 1:
        B0[1] = args.b0

    # CELT 约定 H/N2 沿断面由浅到深；我们的 hgrid 是深端在 x=0，所以翻转后计算
    H_rev = H[::-1]
    N2_rev = N2[::-1]
    x = x_km * 1000.0
    z = z_desc             # CELT 的 np.interp(-z, Z) 要求 z 正向下（Z 为负）
    X = 0.5 * (x[:-1] + x[1:])
    print("CELT 坐标系：H %.0f → %.0f m（浅→深）" % (H_rev[0], H_rev[-1]))

    print("跑 CELT：Nx=%d Nm=%d Nz=%d ..." % (len(X), Nm, args.nz))
    u, p, h, A, B, c, k, uA, uB, pA, pB = celt(
        H_rev, X, A0, B0, N2_rev, 2 * np.pi / (12.4 * 3600), 0.0, 0.01, x, z)
    # 翻回原始方向（x=0 为深端）
    u_save, p_save = u[::-1, ::-1], p[::-1, ::-1]
    uA, uB, pA, pB = uA[::-1], uB[::-1], pA[::-1], pB[::-1]
    h = h[::-1]
    A, B = A[:, ::-1], B[:, ::-1]
    c, k = c[:, ::-1], k[:, ::-1]
    H, x_km = H_rev[::-1], x_km
    print("完成：u %s  |u|max %.4f  |uA| %.4f  |uB| %.4f"
          % (u.shape, np.abs(u).max(), np.abs(uA).max(), np.abs(uB).max()))

    out = args.out or os.path.join(PROJ, "data", "celt_py_%s.npz" % args.case)
    u = u_save; p = p_save
    np.savez(out, u=u, p=p, h=h, A=A, B=B, c=c, k=k,
             uA=uA[:, ::-1], uB=uB[:, ::-1], pA=pA[:, ::-1], pB=pB[:, ::-1],
             X_km=x_km, H_profile=H, z_out=(-z)[::-1], N2_interpolated_values=(N2.T)[::-1],
             x_out=x, A0=A0, B0=B0)
    print("已写", out)


if __name__ == "__main__":
    main()
