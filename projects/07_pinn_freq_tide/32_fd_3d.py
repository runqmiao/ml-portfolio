#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""32_fd_3d.py — 3D 频域内潮 FD 参考解（S5 断面沿 y 周期延拓 + 沿坡地形扰动）。

方程:  (omt^2 - n2(z)) (psi_xx + psi_yy) + omt^2 psi_zz = 0
边界:  z=0 与 z=-H(x,y) psi=0;
       x=0  psi = phi1(z)（与 2D 入射模型同一个深端模态）;
       x=L  辐射 dpsi/dx = i*k1out*psi;
       y 方向周期（NY 列，dy=dx）。

地形:  H3(i,j) = H(x_i) * (1 + amp * sin^2(pi (x_i-x0)/L) * cos(2 pi j / NY))
       x 两端 sin^2=0 -> 边界列与 2D 一致，入射模态/k1out 可直接沿用 2D 的值。

用法: python 32_fd_3d.py --sec S5 --eps 0.1 --ny 16 --amp 0.15
"""
import argparse
import os
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def build_3d(d, ny, amp, ymode=1):
    """返回 A(csc), rhs, ids(n,3: i,k,j), idx(NX,NZ,NY), kbot3(NX,NY), H3(NX,NY)."""
    wet, kbot2, n2, om, eps = d["wet"], d["kbot"], d["n2"], float(d["om"]), float(d["eps"])
    xc, zc, H = d["xc"], d["zc"], d["H"]
    k1out = complex(d["k1out"])
    phi = d["phi"]
    omt = om * (1.0 + 1j * eps)
    NX, NZ = wet.shape
    dx = float(xc[1] - xc[0]); dz = float(abs(zc[1] - zc[0]))
    cx = (omt ** 2 - n2) / dx ** 2
    cz = omt ** 2 / dz ** 2

    x0 = float(xc[0]); L = float(xc[-1] - xc[0])
    w = np.sin(np.pi * (xc - x0) / L) ** 2
    jj = np.arange(ny)
    H3 = H[:, None] * (1.0 + amp * w[:, None] * np.cos(2 * np.pi * ymode * jj[None, :] / ny))
    # kbot3: 满足 -zc[k] <= H3 的最大 k（与 2D 的 kbot 规则一致）
    dep = -zc  # increasing
    kbot3 = np.zeros((NX, ny), dtype=np.int64)
    for i in range(NX):
        for j in range(ny):
            k = np.searchsorted(dep, H3[i, j], side="right") - 1
            kbot3[i, j] = min(max(k, 0), NZ - 1)
    # 边界列（i=0, NX-1）保持 2D 的 kbot，保证和 phi/k1out 自洽
    kbot3[0, :] = kbot2[0]; kbot3[-1, :] = kbot2[-1]

    idx = -np.ones((NX, NZ, ny), dtype=np.int64)
    ids = []
    for i in range(1, NX):
        for j in range(ny):
            for k in range(kbot3[i, j] + 1):
                idx[i, k, j] = len(ids)
                ids.append((i, k, j))
    n = len(ids)
    rows, cols, vals = [], [], []
    rhs = np.zeros(n, dtype=complex)

    def add(r, c, v):
        rows.append(r); cols.append(c); vals.append(v)

    for r, (i, k, j) in enumerate(ids):
        if i < NX - 1:
            add(r, r, -2.0 * cx[k] - 2.0 * cz)
        else:
            add(r, r, cx[k] * (-1.0 + 1j * k1out * dx) - 2.0 * cz)
        add(r, r, -2.0 * cx[k])  # y 方向对角
        # x 邻居
        if i - 1 == 0:
            rhs[r] -= cx[k] * phi[k]
        elif k <= kbot3[i - 1, j]:
            add(r, idx[i - 1, k, j], cx[k])
        if i + 1 < NX and k <= kbot3[i + 1, j]:
            add(r, idx[i + 1, k, j], cx[k])
        # y 邻居（周期）
        for dj in (-1, 1):
            j2 = (j + dj) % ny
            if k <= kbot3[i, j2]:
                add(r, idx[i, k, j2], cx[k])
        # z 邻居
        if k == 0:
            add(r, r, -cz)
        else:
            add(r, idx[i, k - 1, j], cz)
        if k == kbot3[i, j]:
            add(r, r, -cz)
        else:
            add(r, idx[i, k + 1, j], cz)

    A = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    return A, rhs, np.array(ids), idx, kbot3, H3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sec", default="S5")
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--ny", type=int, default=16)
    ap.add_argument("--amp", type=float, default=0.15)
    ap.add_argument("--ymode", type=int, default=1, help="沿 y 的地形波数（1: cos(2πj/ny)，2: cos(4πj/ny)）")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    pp = int(round(args.eps * 100))
    d = np.load(os.path.join(RES, f"fd_damped_{args.sec}_e{pp:02d}.npz"))
    t0 = time.time()
    A, rhs, ids, idx, kbot3, H3 = build_3d(d, args.ny, args.amp, args.ymode)
    n = len(ids)
    NX, NZ = d["wet"].shape
    print(f"sec={args.sec} eps={args.eps} ny={args.ny} amp={args.amp} ymode={args.ymode} n={n} "
          f"nnz={A.nnz} build {time.time()-t0:.1f}s", flush=True)

    t1 = time.time()
    lu = spl.splu(A.tocsc())
    t2 = time.time()
    psi_v = lu.solve(rhs)
    t3 = time.time()
    res = np.linalg.norm(A @ psi_v - rhs) / max(np.linalg.norm(rhs), 1e-30)
    print(f"splu {t2-t1:.1f}s solve {t3-t2:.1f}s residual {res:.2e} "
          f"|psi|max {np.abs(psi_v).max():.3f} nnz(L+U)={lu.nnz}", flush=True)

    psi3 = np.zeros((NX, NZ, args.ny), dtype=np.complex128)
    for r, (i, k, j) in enumerate(ids):
        psi3[i, k, j] = psi_v[r]
    for k in range(int(d["kbot"][0]) + 1):
        psi3[0, k, :] = d["phi"][k]

    # 和 2D 解比：2D 解沿 y 平移
    psi2 = d["psi"]
    ii, kk = np.where(d["wet"])
    m3 = np.zeros((NX, NZ, args.ny), dtype=bool)
    for i in range(1, NX):
        for j in range(args.ny):
            m3[i, :kbot3[i, j] + 1, j] = True
    t = np.abs(psi3[m3])
    # 非对称部分：沿 y 去掉 y 平均
    dev = psi3 - psi3.mean(axis=2, keepdims=True)
    rel_dev = np.linalg.norm(dev[m3]) / np.linalg.norm(psi3[m3])
    print(f"y 方向非对称部分 relL2 = {rel_dev:.4f}  (0 = 纯 2D 解)")

    tag = args.tag or (f"fd3d_{args.sec}_e{pp:02d}_ny{args.ny}_a{int(round(args.amp*100)):02d}"
                        + (f"_ym{args.ymode}" if args.ymode != 1 else ""))
    np.savez_compressed(os.path.join(RES, tag + ".npz"),
                        psi=psi3.astype("c16"), ids=ids, kbot3=kbot3, H3=H3,
                        xc=d["xc"], zc=d["zc"], n2=d["n2"], phi=d["phi"],
                        k1out=d["k1out"], dx=d["dx"], dz=d["dz"], om=d["om"],
                        eps=np.array(args.eps), ny=np.array(args.ny), amp=np.array(args.amp))
    print("saved", tag)


if __name__ == "__main__":
    main()