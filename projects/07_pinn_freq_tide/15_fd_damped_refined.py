#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""15_fd_damped_refined.py — x 向加密的复频率 FD 参考解（照 07 的同一套离散）。

和 07_fd_damped.py 的区别：
  - x 向网格加密 RF 倍（NX = (83-1)*RF + 1），dx 变小；
  - 地形 H_s(x) 由原 83 列 Depth 线性插值，kbot_ref = floor(H_s/dz - 0.5)，
    H_ref = (kbot_ref+1)*dz（和原来一样，让 H 与 kbot 严格对应，PINN 的 mask 才一致）；
  - X=1 的 ghost 用 exp(i k1out dx)（二阶准确；原来是 1 + i k1out dx）。

用法: python 15_fd_damped_refined.py --sec S5 --eps 0.1 --rf 4
输出: results/fd_damped_{sec}ref{rf}_e{XX}.npz （键与 fd_damped_*.npz 相同）
"""
import argparse
import os
import re
import time

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spl

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
MS = os.path.join(HERE, "..", "mitgcm-slope")
NX0, NZ = 83, 200
OM = 2.0 * np.pi / 44712.0
G, ALPHA = 9.81, 1.0e-3


def load_sec(sec):
    d = os.path.join(MS, f"sec_{sec}_lin")
    xc = np.fromfile(os.path.join(d, "XC.001.001.data"), ">f8")
    zc = np.fromfile(os.path.join(d, "RC.data"), ">f8")
    H = np.fromfile(os.path.join(d, "Depth.001.001.data"), ">f8")
    txt = open(os.path.join(d, "data")).read()
    m = re.search(r"Tref\s*=\s*(.*?)\n\s*sRef", txt, re.S)
    vals = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", m.group(1))
    tref = np.array([float(v) for v in vals])
    dz = float(zc[0] - zc[1])
    n2 = np.zeros(NZ)
    n2[1:-1] = G * ALPHA * (tref[:-2] - tref[2:]) / (2.0 * dz)
    n2[0], n2[-1] = n2[1], n2[-2]
    n2 = np.maximum(n2, 1e-9)
    return xc, zc, H, n2, dz


def vertical_modes(n2, nk, dz, omt):
    main = -2.0 / dz ** 2 * np.ones(nk)
    main[0] = main[-1] = -3.0 / dz ** 2
    off = 1.0 / dz ** 2 * np.ones(nk - 1)
    D2 = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
    B = (n2[:nk] - omt ** 2) / omt ** 2
    lam, vec = sla.eig(-D2, np.diag(B))
    pos = np.where(lam.real > 0)[0]
    j = pos[np.argmin(lam.real[pos])]
    phi = vec[:, j]
    phi = phi / np.max(np.abs(phi))
    return np.sqrt(lam[j]), phi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sec", default="S5")
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--rf", type=int, default=4)
    ap.add_argument("--rz", type=int, default=1)
    ap.add_argument("--ghost", default="exp", choices=["exp", "lin"])
    args = ap.parse_args()

    xc0, zc, H0, n2, dz = load_sec(args.sec)
    rf = args.rf
    rz = args.rz
    NZ2 = NZ * rz
    dz = dz / rz
    zc = -(np.arange(NZ2) + 0.5) * dz
    n2 = np.interp((np.arange(NZ2) + 0.5) / rz, np.arange(NZ) + 0.5, n2)
    NX = (NX0 - 1) * rf + 1
    xc = np.linspace(xc0[0], xc0[-1], NX)
    Hs = np.interp(xc, xc0, H0)
    kbot = np.floor(Hs / dz - 0.5).astype(int)
    kbot = np.clip(kbot, 8, NZ2 - 1)
    H = (kbot + 1.0) * dz
    wet = np.zeros((NX, NZ2), bool)
    for i in range(NX):
        wet[i, :kbot[i] + 1] = True
    dx = float(xc[1] - xc[0])
    print(f"sec={args.sec} rf={rf} rz={rz} NX={NX} NZ={NZ2} dx={dx:.1f} dz={dz:.2f} wet={wet.sum()} "
          f"Hmin={H.min():.0f} Hmax={H.max():.0f}")

    omt = OM * (1.0 + 1j * args.eps)
    k1, phi = vertical_modes(n2, int(kbot[0]) + 1, dz, omt)
    k1out, _ = vertical_modes(n2, int(kbot[-1]) + 1, dz, omt)
    print(f"k1={k1:.4e} k1out={k1out:.4e} |exp(-Im k1out L)|={np.exp(-k1out.imag*(xc[-1]-xc[0])):.3f}")

    idx = -np.ones((NX, NZ2), dtype=np.int64)
    ids = []
    for i in range(1, NX):
        for k in range(kbot[i] + 1):
            idx[i, k] = len(ids)
            ids.append((i, k))
    n = len(ids)
    print("unknowns", n)

    rows, cols, vals = [], [], []
    rhs = np.zeros(n, dtype=complex)
    cx_all = (omt ** 2 - n2) / dx ** 2
    cz = omt ** 2 / dz ** 2
    if args.ghost == "exp":
        gfac = np.exp(1j * k1out * dx)
    else:
        gfac = 1.0 + 1j * k1out * dx

    t0 = time.time()
    for r, (i, k) in enumerate(ids):
        if i < NX - 1:
            rows.append(r); cols.append(r); vals.append(-2.0 * cx_all[k] - 2.0 * cz)
        else:
            rows.append(r); cols.append(r)
            vals.append(cx_all[k] * (-2.0 + gfac) - 2.0 * cz)
        for ii in (i - 1, i + 1):
            if ii == 0:
                if k <= kbot[0]:
                    rhs[r] -= cx_all[k] * phi[k]
            elif ii == NX:
                pass
            elif wet[ii, k]:
                rows.append(r); cols.append(idx[ii, k]); vals.append(cx_all[k])
        if k == 0:
            rows.append(r); cols.append(r); vals.append(-cz)
        else:
            rows.append(r); cols.append(idx[i, k - 1]); vals.append(cz)
        if k == kbot[i]:
            rows.append(r); cols.append(r); vals.append(-cz)
        else:
            rows.append(r); cols.append(idx[i, k + 1]); vals.append(cz)
    A = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    print(f"assemble {time.time()-t0:.1f}s  nnz={A.nnz}")

    t0 = time.time()
    psi_v = spl.spsolve(A, rhs)
    res = np.linalg.norm(A @ psi_v - rhs) / max(np.linalg.norm(rhs), 1e-30)
    print(f"solve {time.time()-t0:.1f}s  residual {res:.2e}  |psi|max {np.abs(psi_v).max():.3f}")

    psi = np.zeros((NX, NZ2), dtype=complex)
    for r, (i, k) in enumerate(ids):
        psi[i, k] = psi_v[r]
    for k in range(kbot[0] + 1):
        psi[0, k] = phi[k]

    tag = f"fd_damped_{args.sec}refx{rf}z{rz}_e{int(round(args.eps*100)):02d}"
    np.savez_compressed(os.path.join(RES, tag + ".npz"),
                        psi=psi.astype("c16"), xc=xc, zc=zc, H=H, wet=wet, kbot=kbot,
                        n2=n2, phi=phi, om=np.array(OM), k1out=np.array(k1out),
                        dx=dx, dz=dz, eps=np.array(args.eps))
    print("saved", tag)


if __name__ == "__main__":
    main()