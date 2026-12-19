#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""22_td_fd.py — 时域（含 Rayleigh 阻尼 σ）内潮方程的 FD 时间推进参考解。

时域方程（ψ = 流函数，与 07 的频域方程 (ω̃²−N²)ψ_xx+ω̃²ψ_zz=0 对应）：
    ∂tt(Lψ) + σ ∂t(Lψ) + N²(z) ψ_xx = 0,   L = ∂xx + ∂zz（顶底 ψ=0, ghost=−ψ）
取 ω' = ω·sqrt(1−ε²), σ = 2εω²/ω' ⇒ ω'² + iω'σ = ω²(1+iε)²，与 07 的复频率一致：
周期稳态的复振幅 ≡ 07 的 Ψ。
边界：x=0 给 Re[φ(z)e^{-iω't}]；x=L（列 NX−1）用 ψ=0（阻尼已把振幅压到 1.7%，反射可忽略）。
未知点：i=1..NX−2 的湿点。

时间推进（中心差分）：
  δ = ψ^{n+1}−2ψ^n+ψ^{n−1}
  (1+σΔt/2)·Lmat·δ = −(e^{n+1}−2e^n+e^{n−1}) − (σΔt/2)(e^{n+1}−e^{n−1})
                      − σΔt·Lmat(ψ^n−ψ^{n−1}) − Δt²N²(Dxxmat ψ^n + e^n)
  ψ^{n+1} = δ + 2ψ^n − ψ^{n−1}
e^n 是 x=0 列（i=0）对各行的 forcing（row i=1 的 +ψ_0[k]/dx²）。

用法: python 22_td_fd.py --sec S5 --eps 0.1 --dt 30 --periods 16
"""
import argparse
import os
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sec", default="S5")
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--dt", type=float, default=30.0)
    ap.add_argument("--periods", type=float, default=16.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--ramp", default="cos")
    args = ap.parse_args()

    d = np.load(os.path.join(RES, f"fd_damped_{args.sec}_e{int(round(args.eps*100)):02d}.npz"))
    wet, kbot, n2 = d["wet"], d["kbot"], d["n2"]
    xc, zc, H = d["xc"], d["zc"], d["H"]
    phi = d["phi"]
    om = float(d["om"]); eps = args.eps
    dx = float(xc[1] - xc[0]); dz = float(abs(zc[1] - zc[0]))
    dx2, dz2 = dx ** 2, dz ** 2
    NX, NZ = wet.shape

    omt2 = (om * (1 + 1j * eps)) ** 2            # = om'^2 + i om' sig
    omp = om * np.sqrt(1 - eps ** 2)             # 时域强迫频率
    sig = 2 * eps * om ** 2 / omp
    print(f"om={om:.4e} om'={omp:.4e} sigma={sig:.3e}  T'={2*np.pi/omp:.0f}s")

    # ---------- 未知点：i=1..NX-2 ----------
    idx = -np.ones((NX, NZ), dtype=np.int64)
    ids = []
    for i in range(1, NX - 1):
        for k in range(kbot[i] + 1):
            idx[i, k] = len(ids); ids.append((i, k))
    ids = np.array(ids); n = len(ids)
    ii, kk = ids[:, 0], ids[:, 1]
    print("unknowns", n)

    # ---------- Dxx, Dzz 矩阵 ----------
    rows2, cols2, vals2 = [], [], []
    for j in range(n):
        i, k = int(ii[j]), int(kk[j])
        rows2.append(j); cols2.append(j); vals2.append(-2.0 / dz2)
        if k == 0:
            rows2.append(j); cols2.append(j); vals2.append(-1.0 / dz2)
        else:
            rows2.append(j); cols2.append(idx[i, k - 1]); vals2.append(1.0 / dz2)
        if k == kbot[i]:
            rows2.append(j); cols2.append(j); vals2.append(-1.0 / dz2)
        else:
            rows2.append(j); cols2.append(idx[i, k + 1]); vals2.append(1.0 / dz2)
    rowsx, colsx, valsx = [], [], []
    for j in range(n):
        i, k = int(ii[j]), int(kk[j])
        rowsx.append(j); colsx.append(j); valsx.append(-2.0 / dx2)
        if i - 1 >= 1 and wet[i - 1, k]:
            rowsx.append(j); colsx.append(idx[i - 1, k]); valsx.append(1.0 / dx2)
        if i + 1 <= NX - 2 and wet[i + 1, k]:
            rowsx.append(j); colsx.append(idx[i + 1, k]); valsx.append(1.0 / dx2)
    Dxxm = sp.coo_matrix((valsx, (rowsx, colsx)), shape=(n, n)).tocsr()
    Dzzm = sp.coo_matrix((vals2, (rows2, cols2)), shape=(n, n)).tocsr()
    Lm = (Dxxm + Dzzm).tocsr()

    # ---------- 频域参考（同 Dirichlet@NX-1） ----------
    cx = (omt2 - n2) / dx2; cz = omt2 / dz2
    rr, cc, vv = [], [], []
    rhs = np.zeros(n, complex)
    for j in range(n):
        i, k = int(ii[j]), int(kk[j])
        rr.append(j); cc.append(j); vv.append(-2 * cx[k] - 2 * cz)
        if k == 0 or k == kbot[i]:
            rr.append(j); cc.append(j); vv.append(-cz)
        if k > 0:
            rr.append(j); cc.append(idx[i, k - 1]); vv.append(cz)
        if k < kbot[i]:
            rr.append(j); cc.append(idx[i, k + 1]); vv.append(cz)
        for i2 in (i - 1, i + 1):
            if i2 == 0:
                if k <= kbot[0]:
                    rhs[j] -= cx[k] * phi[k]
            elif i2 <= NX - 2 and wet[i2, k]:
                rr.append(j); cc.append(idx[i2, k]); vv.append(cx[k])
    Am = sp.coo_matrix((vv, (rr, cc)), shape=(n, n)).tocsr()
    psi_freq = spl.spsolve(Am, rhs)
    # 与 07 的解（辐射 BC）对比（同一批未知点上）
    psi07 = d["psi"][ii, kk]
    print("freq(Dirichlet@NX-1) vs 07(radiation) relL2 = %.4f"
          % (np.linalg.norm(psi_freq - psi07) / np.linalg.norm(psi07)))

    # ---------- 时域推进 ----------
    lu = spl.splu(Lm.tocsc())
    dt = args.dt
    T = 2 * np.pi / omp
    nstep = int(round(args.periods * T / dt))
    print(f"dt={dt}  steps={nstep}")

    # 边界 forcing：e(t) 向量（只在 i=1 行）
    b_row = np.where(ii == 1)[0]
    b_k = kk[b_row]
    b_ok = b_k <= kbot[0]
    b_row = b_row[b_ok]; b_k = b_k[b_ok]
    phi_r = np.real(phi[b_k]); phi_i = np.imag(phi[b_k])
    # 平滑开机（0→1 的 cosine ramp，2 个周期内）
    T_ramp = 2 * T

    def force(t):
        e = np.zeros(n, complex)
        amp = 1.0
        if args.ramp == "cos" and t < T_ramp:
            amp = 0.5 * (1 - np.cos(np.pi * t / T_ramp))
        e[b_row] = amp * (phi_r * np.cos(omp * t) + phi_i * np.sin(omp * t)) / dx2
        return e

    psim1 = np.zeros(n, complex)   # ψ^0
    psi0 = np.zeros(n, complex)    # ψ^1
    e0 = force(0.0)
    e1 = force(dt)
    t0 = time.time()
    snap = []  # 存最后若干个周期？
    store = {}
    n_save_from = nstep - int(round(T / dt))  # 最后一个周期逐 (每 5 步) 存
    for step in range(1, nstep):
        t2 = (step + 1) * dt
        e2 = force(t2)
        rhs_v = (-(e2 - 2 * e1 + e0)
                 - (sig * dt / 2) * (e2 - e0)
                 - sig * dt * (Lm @ (psi0 - psim1))
                 - dt ** 2 * n2[kk] * (Dxxm @ psi0 + e1))
        delta = (lu.solve(rhs_v.real) + 1j * lu.solve(rhs_v.imag)) / (1 + sig * dt / 2)
        psi2 = delta + 2 * psi0 - psim1
        if step % 200 == 0:
            print(f"step {step} t={t2:.0f} |psi|max={np.abs(psi2).max():.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        # 存最后一周期的快照（每 5 步）
        if step >= n_save_from and step % 5 == 0:
            store[step] = psi2.astype(np.complex64)
        psim1, psi0, e0, e1 = psi0, psi2, e1, e2

    # 最后一周期的复振幅
    steps = sorted(store.keys())
    acc = np.zeros(n, complex); cnt = 0
    for s in steps:
        t = s * dt
        acc += store[s] * np.exp(1j * omp * t); cnt += 1
    Psi_t = 2 * acc / cnt
    rl = np.linalg.norm(Psi_t - psi_freq) / np.linalg.norm(psi_freq)
    print("time-domain steady complex amplitude vs freq(Dirichlet) relL2 = %.4f" % rl)
    rl7 = np.linalg.norm(Psi_t - psi07) / np.linalg.norm(psi07)
    print("vs 07(radiation) relL2 = %.4f" % rl7)

    tag = args.tag or f"td_fd_{args.sec}_e{int(round(args.eps*100)):02d}"
    np.savez_compressed(os.path.join(RES, tag + ".npz"),
                        psi_freq=psi_freq, psi_t=Psi_t, ii=ii, kk=kk,
                        omp=np.array(omp), sig=np.array(sig), dt=dt,
                        sec=args.sec, eps=args.eps, rel=rl)
    print("saved", tag)


if __name__ == "__main__":
    main()