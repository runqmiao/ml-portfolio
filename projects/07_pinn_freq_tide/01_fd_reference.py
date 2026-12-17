#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""01_fd_reference.py — 频域内潮方程的经典有限差分解（PINN 的对照真值）。

方程（线性、非静压、f=0，流函数 psi = Re[Psi e^{-i w t}]）：
    w^2 * laplacian(Psi) - N^2(z) * d^2 Psi/dx^2 = 0

区域：MITgcm sec_S7_lin 断面（83 x 200 均匀 z 网格，dz=6.79 m）。
边界：
    z = 0            刚盖  Psi = 0
    z = -H(x)        底边界 Psi = 0（沿底流函数为常数，取 0）
    x = x[0] 深端    开边界，入射模态 1：Psi = phi_1(z)（垂向模方程解）
    x = x[-1] 浅端   固壁  Psi = 0

离散：二阶中心差分；顶/底边界用 ghost（Psi_ghost = -Psi）。
输出：results/fd_reference_S7.npz
"""
import os
import re
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import scipy.linalg as sla

HERE = os.path.dirname(os.path.abspath(__file__))
MIT = os.path.join(HERE, "..", "mitgcm-slope", "sec_S7_lin")
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

NX, NZ = 83, 200
OM = 2.0 * np.pi / 44712.0          # M2
G, ALPHA = 9.81, 1.0e-3


def load_grid():
    xc = np.fromfile(os.path.join(MIT, "XC.001.001.data"), ">f8")
    zc = np.fromfile(os.path.join(MIT, "RC.data"), ">f8")
    H = np.fromfile(os.path.join(MIT, "Depth.001.001.data"), ">f8")
    hf = np.fromfile(os.path.join(MIT, "hFacC.001.001.data"), ">f8").reshape(NZ, NX).T
    return xc, zc, H, hf > 0


def load_tref():
    txt = open(os.path.join(MIT, "data")).read()
    m = re.search(r"Tref\s*=\s*(.*?)\n\s*sRef", txt, re.S)
    vals = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", m.group(1))
    tref = np.array([float(v) for v in vals])
    assert tref.size == NZ, tref.size
    return tref


def n2_from_tref(tref, dz):
    n2 = np.zeros(NZ)
    n2[1:-1] = G * ALPHA * (tref[:-2] - tref[2:]) / (2.0 * dz)
    n2[0], n2[-1] = n2[1], n2[-2]
    return np.maximum(n2, 1e-9)


def vertical_mode1(n2, depth, dz, om):
    """垂向结构方程 (N^2-w^2) phi'' + ... 的本征问题，返回模态 1（k 最小）。"""
    nk = int(np.ceil(depth / dz))
    n2c = n2[:nk]
    # D2 的三对角矩阵，顶/底 ghost = -phi（边界半格处 phi=0）
    main = -2.0 / dz**2 * np.ones(nk)
    main[0] = -3.0 / dz**2
    main[-1] = -3.0 / dz**2
    off = 1.0 / dz**2 * np.ones(nk - 1)
    D2 = sp.diags([off, main, off], [-1, 0, 1]).toarray()
    B = (n2c - om**2) / om**2
    lam, vec = sla.eigh(-D2, np.diag(B))
    k2 = lam
    # 模态 1 = 最小正 k^2
    pos = np.where(k2 > 0)[0]
    j = pos[0]
    phi = vec[:, j]
    if phi[0] < 0:
        phi = -phi
    phi = phi / np.max(np.abs(phi))
    return phi, np.sqrt(k2[j]), k2[:5]


def main():
    xc, zc, H, wet = load_grid()
    dz = float(zc[0] - zc[1])
    dx = float(xc[1] - xc[0])
    tref = load_tref()
    n2 = n2_from_tref(tref, dz)
    kbot = np.array([np.where(wet[i])[0][-1] for i in range(NX)])

    print(f"dx={dx:.1f} m  dz={dz:.4f} m  NX={NX} NZ={NZ}  wet={wet.sum()}")
    print(f"H: {H.min():.0f}..{H.max():.0f} m   x: {xc[0]/1e3:.1f}..{xc[-1]/1e3:.1f} km")
    print(f"om={OM:.6e}  om^2={OM**2:.3e}   N2 max={n2.max():.2e} (N2/om2 max {n2.max()/OM**2:.0f})")
    print("N2 near surface:", n2[:5], " > om2 count:", (n2 > OM**2).sum())

    phi, k1, k2s = vertical_mode1(n2, H[0], dz, OM)
    print(f"mode1 k={k1:.3e} 1/m  wavelength={2*np.pi/k1/1e3:.1f} km   first k2 {k2s[:3]}")

    # ---- 未知量编号：i=1..NX-2 的湿格点 ----
    idx = -np.ones((NX, NZ), dtype=int)
    ids = []
    for i in range(1, NX - 1):
        for k in range(kbot[i] + 1):
            idx[i, k] = len(ids)
            ids.append((i, k))
    n = len(ids)
    print("unknowns:", n)

    rows, cols, vals = [], [], []
    rhs = np.zeros(n, dtype=float)
    cx_all = (OM**2 - n2) / dx**2
    cz = OM**2 / dz**2

    def add(r, c, v):
        rows.append(r); cols.append(c); vals.append(v)

    for r, (i, k) in enumerate(ids):
        add(r, r, -2.0 * cx_all[k] - 2.0 * cz)
        # x 方向邻居
        for ii in (i - 1, i + 1):
            if ii == 0:
                # 深端 Dirichlet：phi(z_k)（深度 H[0] 的模态 1）
                if k <= kbot[0]:
                    rhs[r] -= cx_all[k] * phi[k]
            elif ii == NX - 1:
                pass                                    # 浅端固壁 0
            elif wet[ii, k]:
                add(r, idx[ii, k], cx_all[k])
            # 干格点 = 0（岸/底边界）
        # z 方向：顶/底 ghost = -Psi -> 对角多减一份 cz，邻居是上下一格
        if k == 0:
            add(r, r, -cz)                              # ghost -psi
        else:
            add(r, idx[i, k - 1], cz)
        if k == kbot[i]:
            add(r, r, -cz)                              # 底 ghost -psi
        else:
            add(r, idx[i, k + 1], cz)

    A = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    psi_vec = spl.spsolve(A, rhs.astype(complex))
    res = np.linalg.norm(A @ psi_vec - rhs) / max(np.linalg.norm(rhs), 1e-30)
    print(f"FD solve: ||Ax-b||/||b|| = {res:.2e}   |psi|max={np.abs(psi_vec).max():.3e}")

    psi = np.zeros((NX, NZ), dtype=complex)
    for r, (i, k) in enumerate(ids):
        psi[i, k] = psi_vec[r]
    # 边界列（i=0 的 Dirichlet）也填上，便于对照
    for k in range(kbot[0] + 1):
        psi[0, k] = phi[k]

    np.savez_compressed(
        os.path.join(OUT, "fd_reference_S7.npz"),
        psi=psi.astype("c16"), xc=xc, zc=zc, H=H, wet=wet, kbot=kbot,
        n2=n2, phi=phi, om=np.array(OM), k1=np.array(k1), dx=dx, dz=dz,
        tref=tref,
    )
    print("saved", os.path.join(OUT, "fd_reference_S7.npz"))

    # 简单诊断：u = -dpsi/dz，w = dpsi/dx（索引 k 向下增大，z=-dz(k+0.5)）
    u = np.gradient(psi, dz, axis=1)          # = -dpsi/dz
    w = np.gradient(psi, dx, axis=0)
    print(f"|u|max={np.abs(u).max():.3e}  |w|max={np.abs(w).max():.3e}  ratio |w/u|={np.abs(w).max()/np.abs(u).max():.3f}")
    print("psi amplitude by x (max over z):", np.round(np.abs(psi[:, :]).max(1)[::10], 3))


if __name__ == "__main__":
    main()