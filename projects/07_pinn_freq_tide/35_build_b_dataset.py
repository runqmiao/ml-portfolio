#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""35_build_b_dataset.py — 路线 B 数据集：25 个断面的频域 FD 细网格解 + m× 粗网格解（插值回细网格）。

用法: python 35_build_b_dataset.py --m 2 --out b_dataset_e10.npz   （m=3/4 同理）

细网格: 原 MITgcm 网格 (NX=83, NZ=200)，eps=0.1，入射模型（同 07_fd_damped.py）。
粗网格: x、z 各隔点取 1（NXc=42, NZc=100，dx_c=2dx, dz_c=2dz），同一个边值问题重新离散求解，
        再线性插值回细网格（干点为 0）。
输出: results/b_dataset_e10.npz
  secs(25,)  fine(25,83,200) c16  coarse_interp(25,83,200) c16  wet(25,83,200) bool
  H(25,83)  kbot(25,83)  xc(25,83)  zc(25,200)  n2(25,200)  phi(25,200?)  k1out(25)  dx(25) dz(25)
"""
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
NX, NZ = 83, 200
OM = 2.0 * np.pi / 44712.0
G, ALPHA = 9.81, 1.0e-3


def find_dir(sec):
    for suf in ("_lin", "_linA"):
        p = os.path.join(MS, f"sec_{sec}{suf}")
        if os.path.isdir(p):
            return p
    return None


def load_sec(sec):
    d = find_dir(sec)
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


def solve_fd(xc, zc, wet, n2, phi, k1out, omt):
    """同一个边值问题的 FD 解（和 07_fd_damped.py 的组装一致）。"""
    dx = float(xc[1] - xc[0]); dz = float(abs(zc[1] - zc[0]))
    NXl, NZl = wet.shape
    kbot = np.array([np.where(wet[i])[0][-1] for i in range(NXl)])
    idx = -np.ones((NXl, NZl), dtype=int)
    ids = []
    for i in range(1, NXl):
        for k in range(kbot[i] + 1):
            idx[i, k] = len(ids); ids.append((i, k))
    n = len(ids)
    rows, cols, vals = [], [], []
    rhs = np.zeros(n, dtype=complex)
    cx_all = (omt ** 2 - n2) / dx ** 2
    cz = omt ** 2 / dz ** 2

    def add(r, c, v):
        rows.append(r); cols.append(c); vals.append(v)

    for r, (i, k) in enumerate(ids):
        if i < NXl - 1:
            add(r, r, -2.0 * cx_all[k] - 2.0 * cz)
        else:
            add(r, r, cx_all[k] * (-1.0 + 1j * k1out * dx) - 2.0 * cz)
        for ii in (i - 1, i + 1):
            if ii == 0:
                if k <= kbot[0]:
                    rhs[r] -= cx_all[k] * phi[k]
            elif ii == NXl:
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
    psi = np.zeros((NXl, NZl), dtype=complex)
    for r, (i, k) in enumerate(ids):
        psi[i, k] = psi_v[r]
    for k in range(kbot[0] + 1):
        psi[0, k] = phi[k]
    return psi, kbot, res


def coarsen_m(xc, zc, kbot, n2, omt, m=2):
    """m× 粗化：wet 掩码按 kbot[::m]//m 取（和细网格 hFacC 掩码一致，不用 Depth）。"""
    xc_c = xc[::m]; zc_c = zc[::m]
    n2_c = n2[::m].copy()
    kbot_c = kbot[::m] // m
    wet_c = np.zeros((len(xc_c), len(zc_c)), dtype=bool)
    for i in range(len(xc_c)):
        wet_c[i, :kbot_c[i] + 1] = True
    k1c, phi_c = vertical_modes(n2_c, int(kbot_c[0]) + 1, float(abs(zc_c[1] - zc_c[0])), omt)
    k1out_c, _ = vertical_modes(n2_c, int(kbot_c[-1]) + 1, float(abs(zc_c[1] - zc_c[0])), omt)
    return xc_c, zc_c, wet_c, n2_c, k1c, phi_c, k1out_c


def interp_coarse_to_fine(psi_c, wet_c, xc_f, zc_f, m=2):
    """粗网格场 (NXc,NZc) 线性插值回细网格 (NX,NZ)；干点取 0。"""
    NXc, NZc = psi_c.shape
    NXf, NZf = len(xc_f), len(zc_f)
    v = np.where(wet_c, psi_c, 0.0)
    # z 方向：每一列先插值到细 z（从粗的 NZc 个点）
    zc_c_idx = np.arange(0, NZf, m)[:NZc]
    out_z = np.zeros((NXc, NZf), dtype=complex)
    for i in range(NXc):
        col = v[i]
        re = np.interp(np.arange(NZf), zc_c_idx, col.real)
        im = np.interp(np.arange(NZf), zc_c_idx, col.imag)
        out_z[i] = re + 1j * im
    # x 方向：偶数/奇数
    out = np.zeros((NXf, NZf), dtype=complex)
    xc_c_idx = np.arange(0, NXf, m)[:NXc]
    for k in range(NZf):
        re = np.interp(np.arange(NXf), xc_c_idx, out_z[:, k].real)
        im = np.interp(np.arange(NXf), xc_c_idx, out_z[:, k].imag)
        out[:, k] = re + 1j * im
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=2)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--out", default="b_dataset_e10.npz")
    args = ap.parse_args()
    m = args.m
    secs = []
    for s in sorted(os.listdir(MS)):
        if s.startswith("sec_") and (s.endswith("_lin") or s.endswith("_linA")):
            nm = s[4:-4] if s.endswith("_lin") else s[4:-5]
            if nm not in secs:
                secs.append(nm)
    print(len(secs), secs, flush=True)
    omt = OM * (1.0 + 1j * args.eps)
    fine_l, coarse_l, wet_l, H_l, kbot_l = [], [], [], [], []
    xc_l, zc_l, n2_l, k1out_l, dx_l, dz_l, res_l = [], [], [], [], [], [], []
    for sec in secs:
        t0 = time.time()
        xc, zc, H, wet, n2, dz = load_sec(sec)
        k1, phi = vertical_modes(n2, int(np.where(wet[0])[0][-1]) + 1, dz, omt)
        k1out, _ = vertical_modes(n2, int(np.where(wet[-1])[0][-1]) + 1, dz, omt)
        psi_f, kbot, resf = solve_fd(xc, zc, wet, n2, phi, k1out, omt)

        xc_c, zc_c, wet_c, n2_c, k1c, phi_c, k1out_c = coarsen_m(xc, zc, kbot, n2, omt, m)
        # 垂直模态特征向量的全局相位不定：把粗网格的 phi_c 对齐到细网格的 phi
        # 粗 k 对应细 m*k（zc_c[k]=zc[m*k]），所以和 phi[::m] 比
        ph = np.vdot(phi_c, phi[::m][:len(phi_c)])
        phi_c = phi_c * np.exp(1j * np.angle(ph))
        psi_c, kbot_c, resc = solve_fd(xc_c, zc_c, wet_c, n2_c, phi_c, k1out_c, omt)
        ci = interp_coarse_to_fine(psi_c, wet_c, xc, zc, m)
        rel = np.linalg.norm((ci - psi_f)[wet]) / np.linalg.norm(psi_f[wet])
        print(f"{sec:9s} wet={wet.sum():5d} resf={resf:.1e} resc={resc:.1e} "
              f"|psi|max={np.abs(psi_f).max():.3f} coarse_interp relL2={rel:.4f} {time.time()-t0:.1f}s", flush=True)

        fine_l.append(psi_f.astype("c16")); coarse_l.append(ci.astype("c16"))
        wet_l.append(wet); H_l.append(H); kbot_l.append(kbot)
        xc_l.append(xc); zc_l.append(zc); n2_l.append(n2)
        k1out_l.append(k1out); dx_l.append(float(xc[1] - xc[0])); dz_l.append(dz)

    np.savez_compressed(os.path.join(RES, args.out),
                        secs=np.array(secs), fine=np.stack(fine_l), coarse_interp=np.stack(coarse_l),
                        wet=np.stack(wet_l), H=np.stack(H_l), kbot=np.stack(kbot_l),
                        xc=np.stack(xc_l), zc=np.stack(zc_l),
                        n2=np.stack(n2_l), k1out=np.array(k1out_l),
                        dx=np.array(dx_l), dz=np.array(dz_l), eps=np.array(args.eps))
    print("saved", args.out)


if __name__ == "__main__":
    main()