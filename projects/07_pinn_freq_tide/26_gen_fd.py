#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""26_gen_fd.py — 「正压潮—地形生成内潮」频域 FD 参考解（复频率阻尼）。

算子与 07 完全同款：(omt²−N²) Ψ_xx + omt² Ψ_zz = 0，只换边界：
  z=0  : Ψ = Q （常数；= 单位宽度的正压潮输运 —— 深度无关的 barotropic 流）
  z=−H : Ψ = 0 （海底是流线）
  x=0  : 辐射 ∂xΨ = −i k1 Ψ   （深端外向）
  x=L  : 辐射 ∂xΨ = +i k1out Ψ（浅端外向）
未知点：i=0..NX−1 的全部湿点。
流场：u=Ψ_z（深度平均 = Q/H，正压），w=−Ψ_x；Ψ=Q(z+H)/H 是正压部分，
剩下的（带 N² 的响应）就是地形生成的内潮。

用法: python 26_gen_fd.py --sec S5 --eps 0.1
"""
import argparse
import os

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spl

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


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
    ap.add_argument("--Q", type=float, default=1.0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    d = np.load(os.path.join(RES, f"fd_damped_{args.sec}_e{int(round(args.eps*100)):02d}.npz"))
    wet, kbot, n2 = d["wet"], d["kbot"], d["n2"]
    xc, zc, H = d["xc"], d["zc"], d["H"]
    om, eps = float(d["om"]), float(d["eps"])
    k1out = complex(d["k1out"])
    dx = float(xc[1] - xc[0]); dz = float(abs(zc[1] - zc[0]))
    NX, NZ = wet.shape
    omt = om * (1.0 + 1j * eps)
    k1, _ = vertical_modes(n2, int(kbot[0]) + 1, dz, omt)

    cx = (omt ** 2 - n2) / dx ** 2
    cz = omt ** 2 / dz ** 2

    idx = -np.ones((NX, NZ), dtype=np.int64)
    ids = []
    for i in range(NX):
        for k in range(kbot[i] + 1):
            idx[i, k] = len(ids); ids.append((i, k))
    n = len(ids)
    rows, cols, vals = [], [], []
    rhs = np.zeros(n, dtype=complex)
    Q = args.Q

    def add(r, c, v):
        rows.append(r); cols.append(c); vals.append(v)

    for r, (i, k) in enumerate(ids):
        if i == 0:                                   # 左端辐射（向 −x）
            add(r, r, cx[k] * (-1.0 + 1j * k1 * dx) - 2.0 * cz)
            if wet[1, k]:
                add(r, idx[1, k], cx[k])
        elif i == NX - 1:                            # 右端辐射（向 +x）
            add(r, r, cx[k] * (-1.0 + 1j * k1out * dx) - 2.0 * cz)
            if wet[i - 1, k]:
                add(r, idx[i - 1, k], cx[k])
        else:
            add(r, r, -2.0 * cx[k] - 2.0 * cz)
            for ii in (i - 1, i + 1):
                if wet[ii, k]:
                    add(r, idx[ii, k], cx[k])
        # 垂直
        if k == 0:                                   # 顶：ghost = 2Q − ψ_0
            add(r, r, -cz)
            rhs[r] -= 2.0 * Q * cz
        else:
            add(r, idx[i, k - 1], cz)
        if k == kbot[i]:                             # 底：ghost = −ψ
            add(r, r, -cz)
        else:
            add(r, idx[i, k + 1], cz)

    A = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    psi_v = spl.spsolve(A, rhs)
    res = np.linalg.norm(A @ psi_v - rhs) / max(np.linalg.norm(rhs), 1e-30)
    print(f"sec={args.sec} eps={eps} n={n} |psi|max {np.abs(psi_v).max():.3f} relres {res:.2e}")

    # 正压部分 psi_bt = Q*(z+H)/H，余下的是斜压(内潮)部分
    zz = np.zeros((NX, NZ)); ww = np.zeros((NX, NZ), bool)
    ii = np.array([p[0] for p in ids]); kk = np.array([p[1] for p in ids])
    zz[ii, kk] = zc[kk]; ww[ii, kk] = True
    bt = np.zeros(n, complex)
    for j, (i, k) in enumerate(ids):
        bt[j] = Q * (zc[k] + H[i]) / H[i]
    bc = psi_v - bt
    print("rms|psi| = %.4f, rms|barotropic| = %.4f, rms|baroclinic| = %.4f"
          % (np.sqrt(np.mean(np.abs(psi_v) ** 2)), np.sqrt(np.mean(np.abs(bt) ** 2)),
             np.sqrt(np.mean(np.abs(bc) ** 2))))

    tag = args.tag or f"fd_gen_{args.sec}_e{int(round(args.eps*100)):02d}"
    np.savez_compressed(os.path.join(RES, tag + ".npz"),
                        psi=psi_v.astype("c16"), psi_bt=bt.astype("c16"),
                        psi_bc=bc.astype("c16"), ii=ii, kk=kk,
                        xc=xc, zc=zc, H=H, wet=wet, kbot=kbot, n2=n2,
                        om=np.array(om), eps=np.array(eps), k1=np.array(k1),
                        k1out=np.array(k1out), dx=dx, dz=dz, Q=np.array(Q))
    print("saved", tag)


if __name__ == "__main__":
    main()