#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""07_fd_damped.py — 复频率（Rayleigh 阻尼）版频域内潮 FD 参考解，任意断面。

omega -> omega*(1+i*eps)，记 omt。方程与 01b 相同：
    (omt^2 - n2) psi_xx + omt^2 psi_zz = 0
边界：z=0 与 z=-H(x) psi=0；x=0 psi=phi1(z;omt)；x=L 辐射 dpsi/dx = i k1out psi。
垂直模态 k^2 是复广义特征值问题 (-D2 phi = k^2 B phi, B=(n2-omt^2)/omt^2)。
用法: python 07_fd_damped.py --sec S5 --eps 0.1
"""
import argparse
import os
import re

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spl

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
MS = os.path.join(HERE, "..", "mitgcm-slope")
NX, NZ = 83, 200
OM = 2.0 * np.pi / 44712.0
G, ALPHA = 9.81, 1.0e-3


def load_sec(sec):
    d = os.path.join(MS, f"sec_{sec}_lin")
    xc = np.fromfile(os.path.join(d, "XC.001.001.data"), ">f8")
    zc = np.fromfile(os.path.join(d, "RC.data"), ">f8")
    H = np.fromfile(os.path.join(d, "Depth.001.001.data"), ">f8")
    hf = np.fromfile(os.path.join(d, "hFacC.001.001.data"), ">f8").reshape(NZ, NX).T
    txt = open(os.path.join(d, "data")).read()
    m = re.search(r"Tref\s*=\s*(.*?)\n\s*sRef", txt, re.S)
    vals = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", m.group(1))
    tref = np.array([float(v) for v in vals])
    dz = float(zc[0] - zc[1])
    n2 = np.zeros(NZ)
    n2[1:-1] = G * ALPHA * (tref[:-2] - tref[2:]) / (2.0 * dz)
    n2[0], n2[-1] = n2[1], n2[-2]
    n2 = np.maximum(n2, 1e-9)
    return xc, zc, H, hf > 0, n2, dz


def vertical_modes(n2, nk, dz, omt):
    """复广义本征：-D2 phi = k^2 B phi, B=(n2[:nk]-omt^2)/omt^2。返回全部 k^2 与模态 1 向量。"""
    main = -2.0 / dz ** 2 * np.ones(nk)
    main[0] = main[-1] = -3.0 / dz ** 2
    off = 1.0 / dz ** 2 * np.ones(nk - 1)
    D2 = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
    B = (n2[:nk] - omt ** 2) / omt ** 2
    lam, vec = sla.eig(-D2, np.diag(B))
    # 模态 1：Re(k^2)>0 中最小的 Re
    pos = np.where(lam.real > 0)[0]
    j = pos[np.argmin(lam.real[pos])]
    phi = vec[:, j]
    phi = phi / np.max(np.abs(phi))
    return np.sqrt(lam[j]), phi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sec", default="S5")
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    xc, zc, H, wet, n2, dz = load_sec(args.sec)
    dx = float(xc[1] - xc[0])
    kbot = np.array([np.where(wet[i])[0][-1] for i in range(NX)])
    omt = OM * (1.0 + 1j * args.eps)

    k1, phi = vertical_modes(n2, int(kbot[0]) + 1, dz, omt)
    k1out, _ = vertical_modes(n2, int(kbot[-1]) + 1, dz, omt)
    print(f"sec={args.sec} eps={args.eps} dx={dx:.1f} dz={dz:.2f} wet={wet.sum()} "
          f"k1={k1:.3e} k1out={k1out:.3e} |exp(-Im k1out L)|={np.exp(-k1out.imag*(xc[-1]-xc[0])):.3f}")

    idx = -np.ones((NX, NZ), dtype=int)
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

    def add(r, c, v):
        rows.append(r); cols.append(c); vals.append(v)

    for r, (i, k) in enumerate(ids):
        if i < NX - 1:
            add(r, r, -2.0 * cx_all[k] - 2.0 * cz)
        else:
            add(r, r, cx_all[k] * (-1.0 + 1j * k1out * dx) - 2.0 * cz)
        for ii in (i - 1, i + 1):
            if ii == 0:
                if k <= kbot[0]:
                    rhs[r] -= cx_all[k] * phi[k]
            elif ii == NX:
                pass
            elif wet[ii, k]:
                add(r, idx[ii, k], cx_all[k])
        if k == 0:
            add(r, r, -cz)
        else:
            add(r, idx[i, k - 1], cz)
        if k == kbot[i]:
            add(r, r, -cz)
        else:
            add(r, idx[i, k + 1], cz)

    A = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    psi_v = spl.spsolve(A, rhs)
    res = np.linalg.norm(A @ psi_v - rhs) / max(np.linalg.norm(rhs), 1e-30)
    print(f"residual {res:.2e}  |psi|max {np.abs(psi_v).max():.3f}")

    psi = np.zeros((NX, NZ), dtype=complex)
    for r, (i, k) in enumerate(ids):
        psi[i, k] = psi_v[r]
    for k in range(kbot[0] + 1):
        psi[0, k] = phi[k]

    tag = args.tag or f"fd_damped_{args.sec}_e{int(round(args.eps*100)):02d}"
    np.savez_compressed(os.path.join(RES, tag + ".npz"),
                        psi=psi.astype("c16"), xc=xc, zc=zc, H=H, wet=wet, kbot=kbot,
                        n2=n2, phi=phi, om=np.array(OM), k1out=np.array(k1out),
                        dx=dx, dz=dz, eps=np.array(args.eps))
    print("saved", tag)


if __name__ == "__main__":
    main()