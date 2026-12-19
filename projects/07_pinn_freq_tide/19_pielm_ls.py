#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""19_pielm_ls.py — 离散残差 + 随机特征 + 线性最小二乘（PIELM 式解法）。

和 18 用同一套 5 点离散残差，但输出层不做 Adam 训练，而是把残差写成系数 c 的
线性最小二乘问题直接解：
  min_c || A Phi c + b ||^2
其中 A 是 07 的离散算子（n×n 稀疏，复数），b 是 x=0 Dirichlet 项，
Phi = mask * tanh(特征 W + b) 为 n×M 的随机特征设计矩阵。
用法: python 19_pielm_ls.py --sec S5 --M 800 --seed 0
"""
import argparse
import os
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def build_operator(d):
    wet, kbot, n2, om, eps = d["wet"], d["kbot"], d["n2"], float(d["om"]), float(d["eps"])
    xc, zc, psi = d["xc"], d["zc"], d["psi"]
    k1out = complex(d["k1out"])
    omt = om * (1.0 + 1j * eps)
    dx = float(xc[1] - xc[0]); dz = float(abs(zc[1] - zc[0]))
    cx = (omt ** 2 - n2) / dx ** 2
    cz = omt ** 2 / dz ** 2
    NX, NZ = wet.shape
    idx = -np.ones((NX, NZ), dtype=np.int64)
    ids = []
    for i in range(1, NX):
        for k in range(kbot[i] + 1):
            idx[i, k] = len(ids); ids.append((i, k))
    n = len(ids)
    rows, cols, vals = [], [], []
    rhs = np.zeros(n, dtype=complex)

    def add(r, c, v):
        rows.append(r); cols.append(c); vals.append(v)

    for r, (i, k) in enumerate(ids):
        if i < NX - 1:
            add(r, r, -2.0 * cx[k] - 2.0 * cz)
        else:
            add(r, r, cx[k] * (-1.0 + 1j * k1out * dx) - 2.0 * cz)
        for ii in (i - 1, i + 1):
            if ii == 0:
                if k <= kbot[0]:
                    rhs[r] -= cx[k] * d["phi"][k]
            elif ii == NX:
                pass
            elif wet[ii, k]:
                add(r, idx[ii, k], cx[k])
        if k == 0:
            add(r, r, -cz)
        else:
            add(r, idx[i, k - 1], cz)
        if k == kbot[i]:
            add(r, r, -cz)
        else:
            add(r, idx[i, k + 1], cz)
    A = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    return A, rhs, idx, np.array(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sec", default="S5")
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--M", type=int, default=800)
    ap.add_argument("--kx", type=int, default=6)
    ap.add_argument("--kz", type=int, default=6)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    rng = np.random.RandomState(args.seed)
    d = np.load(os.path.join(RES, f"fd_damped_{args.sec}_e{int(round(args.eps*100)):02d}.npz"))
    wet, kbot, H = d["wet"], d["kbot"], d["H"]
    xc, zc = d["xc"], d["zc"]
    Hmax = float(H.max()); x0 = float(xc[0]); L = float(xc[-1] - xc[0])
    X1 = (xc - x0) / L; Zn = zc / Hmax

    A, rhs, idx, ids = build_operator(d)
    n = len(ids)
    ii, kk = ids[:, 0], ids[:, 1]
    X = X1[ii]; Z = Zn[kk]
    mask = Z * (Z + H[ii] / Hmax)

    feats = [X, Z]
    for k in range(1, args.kx + 1):
        feats += [np.sin(2 * np.pi * k * X), np.cos(2 * np.pi * k * X)]
    for k in range(1, args.kz + 1):
        feats += [np.sin(2 * np.pi * k * Z), np.cos(2 * np.pi * k * Z)]
    F = np.stack(feats, 1)
    d0 = F.shape[1]
    W1 = rng.randn(d0, args.M) * (args.scale / np.sqrt(d0))
    b1 = rng.randn(args.M) * args.scale
    Hd = np.tanh(F @ W1 + b1) * mask[:, None]

    t0 = time.time()
    Zmat = (A @ Hd.astype(np.complex128))
    print("A@Phi done %.1fs, shape" % (time.time() - t0), Zmat.shape)
    # 正规方程（加小岭）
    G = Zmat.conj().T @ Zmat
    g = Zmat.conj().T @ rhs
    lam = 1e-14 * np.trace(G).real / args.M
    c = np.linalg.solve(G + lam * np.eye(args.M), g)
    pred = Hd @ c
    truth = d["psi"][ii, kk]
    rl = np.linalg.norm(pred - truth) / np.linalg.norm(truth)
    res = np.linalg.norm(Zmat @ c - rhs) / np.linalg.norm(rhs)
    print(f"M={args.M} seed={args.seed} relL2={rl:.4f} relres={res:.3e} ({time.time()-t0:.0f}s)")
    tag = args.tag or f"pielm_{args.sec}_M{args.M}_s{args.seed}"
    np.savez_compressed(os.path.join(RES, tag + ".npz"), pred=pred, ii=ii, kk=kk, rel=rl, eps=args.eps, sec=args.sec)


if __name__ == "__main__":
    main()