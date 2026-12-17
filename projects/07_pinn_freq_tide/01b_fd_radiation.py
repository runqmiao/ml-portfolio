#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""01b_fd_radiation.py — 频域内潮方程 + 浅端辐射条件的 FD 解。

在 01_fd_reference.py 的方程/网格上，把浅端 x=L 的固壁 Dirichlet 换成
一阶辐射条件：dPsi/dx = i k1_out Psi  （出射，朝 +x），
其中 k1_out 是浅端局部深度 H[-1] 的模态 1 波数。

边界：z=0, z=-H(x): Psi=0；x=0: Psi=phi1(z)（实数入射）；x=L: 辐射。
解为复数。输出 results/fd_rad_S7.npz
"""
import os
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import scipy.linalg as sla

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
NX, NZ = 83, 200


def main():
    d = np.load(os.path.join(RES, "fd_reference_S7.npz"))
    xc, zc, H, wet, kbot = d["xc"], d["zc"], d["H"], d["wet"], d["kbot"]
    n2, phi, om, dx, dz = d["n2"], d["phi"], float(d["om"]), float(d["dx"]), float(d["dz"])

    # 浅端局部模态 1 的 k
    nk = int(kbot[-1]) + 1
    main = -2.0 / dz**2 * np.ones(nk)
    main[0] = main[-1] = -3.0 / dz**2
    off = 1.0 / dz**2 * np.ones(nk - 1)
    D2 = sp.diags([off, main, off], [-1, 0, 1]).toarray()
    B = (n2[:nk] - om**2) / om**2
    lam, _ = sla.eigh(-D2, np.diag(B))
    k1out = np.sqrt(np.min(lam[lam > 0]))
    print(f"k1_out = {k1out:.3e} (lambda {2*np.pi/k1out/1e3:.1f} km)")

    idx = -np.ones((NX, NZ), dtype=int)
    ids = []
    for i in range(1, NX):
        for k in range(kbot[i] + 1):
            idx[i, k] = len(ids); ids.append((i, k))
    n = len(ids); print("unknowns", n)

    rows, cols, vals = [], [], []
    rhs = np.zeros(n, dtype=complex)
    cx_all = (om**2 - n2) / dx**2
    cz = om**2 / dz**2

    def add(r, c, v):
        rows.append(r); cols.append(c); vals.append(v)

    for r, (i, k) in enumerate(ids):
        if i < NX - 1:
            add(r, r, -2.0 * cx_all[k] - 2.0 * cz)
        else:
            # 辐射: psi[NX] = (1 + i k dx) psi[NX-1]
            add(r, r, cx_all[k] * (-1.0 + 1j * k1out * dx) - 2.0 * cz)
        for ii in (i - 1, i + 1):
            if ii == 0:
                if k <= kbot[0]:
                    rhs[r] -= cx_all[k] * phi[k]
            elif ii == NX:
                pass  # 已通过辐射条件替代
            elif wet[ii, k]:
                add(r, idx[ii, k], cx_all[k])
            elif ii == NX - 1 and i == NX - 1:
                pass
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
    res = np.linalg.norm(A @ psi_v - rhs) / np.linalg.norm(rhs)
    print(f"residual {res:.2e}  |psi|max {np.abs(psi_v).max():.3f}  |psi|rms {np.sqrt((np.abs(psi_v)**2).mean()):.3f}")

    psi = np.zeros((NX, NZ), dtype=complex)
    for r, (i, k) in enumerate(ids):
        psi[i, k] = psi_v[r]
    for k in range(kbot[0] + 1):
        psi[0, k] = phi[k]

    np.savez_compressed(os.path.join(RES, "fd_rad_S7.npz"),
                        psi=psi.astype("c16"), xc=xc, zc=zc, H=H, wet=wet, kbot=kbot,
                        n2=n2, phi=phi, om=np.array(om), k1out=np.array(k1out), dx=dx, dz=dz)
    print("saved results/fd_rad_S7.npz")


if __name__ == "__main__":
    main()
