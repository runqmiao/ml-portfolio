#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""39_invert_gamma.py — 用可微 PINN 反演层结缩放参数 γ（N² → γ·N²）。

设定（S5 断面，ε=0.1，入射模型）：
  真值：γ=1 的 FD 解 ψ_obs（fd_damped_S5_e10.npz），只在稀疏观测点上给网络看；
  未知：γ（标量，初值 γ0≠1）和网络权重 θ；
  loss = ‖P_γ(A_γ ψθ − b_γ)‖² / L0  +  wdata · Σ_obs |ψθ − ψ_obs|² / Σ_obs |ψ_obs|²
  θ 用 21 的线性打分写法反传；γ 用中心差分 dJ/dγ（固定 θ，J = 物理项）梯度下降。
  A_γ, b_γ 由 γ·N² 重新组装（垂直模态重求 + 相位归一到 argmax 实正），P_γ = ILU(A_γ)。

用法: python 39_invert_gamma.py --gamma0 0.7 --steps 6000 --device mps --tag inv_g07
"""
import argparse
import os
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

import importlib.util
_spec = importlib.util.spec_from_file_location("m07", os.path.join(HERE, "07_fd_damped.py"))
m07 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(m07)

NX, NZ = 83, 200


def make_system(gamma, n2, kbot, wet, omt, dx, dz):
    """γ·N² 下的离散算子 A、右端 b、未知点 ids。"""
    n2g = gamma * n2
    k1, phi = m07.vertical_modes(n2g, int(kbot[0]) + 1, dz, omt)
    j = np.argmax(np.abs(phi)); phi = phi * np.exp(-1j * np.angle(phi[j]))
    k1out, _ = m07.vertical_modes(n2g, int(kbot[-1]) + 1, dz, omt)
    cx = (omt ** 2 - n2g) / dx ** 2
    cz = omt ** 2 / dz ** 2
    idx = -np.ones((NX, NZ), dtype=np.int64)
    ids = []
    for i in range(1, NX):
        for k in range(kbot[i] + 1):
            idx[i, k] = len(ids); ids.append((i, k))
    n = len(ids)
    rr, cc, vv = [], [], []
    rhs = np.zeros(n, dtype=complex)
    for r, (i, k) in enumerate(ids):
        if i < NX - 1:
            rr.append(r); cc.append(r); vv.append(-2.0 * cx[k] - 2.0 * cz)
        else:
            rr.append(r); cc.append(r); vv.append(cx[k] * (-1.0 + 1j * k1out * dx) - 2.0 * cz)
        for jj in (i - 1, i + 1):
            if jj == 0:
                if k <= kbot[0]:
                    rhs[r] -= cx[k] * phi[k]
            elif jj == NX:
                pass
            elif wet[jj, k]:
                rr.append(r); cc.append(idx[jj, k]); vv.append(cx[k])
        if k == 0:
            rr.append(r); cc.append(r); vv.append(-cz)
        else:
            rr.append(r); cc.append(idx[i, k - 1]); vv.append(cz)
        if k == kbot[i]:
            rr.append(r); cc.append(r); vv.append(-cz)
        else:
            rr.append(r); cc.append(idx[i, k + 1]); vv.append(cz)
    A = sp.coo_matrix((vv, (rr, cc)), shape=(n, n)).tocsr()
    return A, rhs, np.array(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gamma0", type=float, default=0.7)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wdata", type=float, default=1.0)
    ap.add_argument("--kupd", type=int, default=100)
    ap.add_argument("--delta", type=float, default=0.01)
    ap.add_argument("--egamma", type=float, default=5e-3)
    ap.add_argument("--obs_frac", type=float, default=0.05)
    ap.add_argument("--fixed", type=int, default=0)
    ap.add_argument("--gmode", default="gd", choices=["gd", "newton"])
    ap.add_argument("--gmax", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = torch.device(args.device)

    d = np.load(os.path.join(RES, "fd_damped_S5_e10.npz"))
    wet, kbot, n2, H = d["wet"], d["kbot"], d["n2"], d["H"]
    xc, zc = d["xc"], d["zc"]
    om = float(d["om"]); eps = float(d["eps"]); omt = om * (1.0 + 1j * eps)
    dx = float(d["dx"]); dz = float(d["dz"])
    Hmax = float(H.max()); x0 = float(xc[0]); L = float(xc[-1] - xc[0])
    X1 = (xc - x0) / L; Zn = zc / Hmax

    # γ=1 的相位基准：用本脚本约定（argmax 实正）重算 φ，把 FD 真值对齐相位
    _, phi0 = m07.vertical_modes(n2, int(kbot[0]) + 1, dz, omt)
    j = np.argmax(np.abs(phi0)); phi0 = phi0 * np.exp(-1j * np.angle(phi0[j]))
    theta = np.angle(np.vdot(phi0, d["phi"]))
    psi_obs = d["psi"] * np.exp(-1j * theta)          # 本约定下的真值场
    psi_true = psi_obs

    A, rhs, ids = make_system(args.gamma0, n2, kbot, wet, omt, dx, dz)
    n = len(ids)
    ii, kk = ids[:, 0], ids[:, 1]

    # 观测点：湿未知点里随机取 obs_frac
    obs_sel = rng.choice(n, size=int(args.obs_frac * n), replace=False)
    obs_sel = np.sort(obs_sel)
    psi_obs_v = psi_obs[ii, kk][obs_sel]
    obs_t = torch.tensor(obs_sel, device=dev)
    obsRe = torch.tensor(psi_obs_v.real.astype(np.float32), device=dev)
    obsIm = torch.tensor(psi_obs_v.imag.astype(np.float32), device=dev)
    obs_den = float(np.sum(np.abs(psi_obs_v) ** 2))
    psi_true_v = psi_true[ii, kk]

    # 特征（同 21） + masknorm
    X = X1[ii]; Z = Zn[kk]
    feats = [X, Z]
    for k in range(1, 7):
        feats += [np.sin(2 * np.pi * k * X), np.cos(2 * np.pi * k * X)]
    for k in range(1, 7):
        feats += [np.sin(2 * np.pi * k * Z), np.cos(2 * np.pi * k * Z)]
    F = torch.tensor(np.stack(feats, 1).astype(np.float32), device=dev)
    hh = (H[ii] / Hmax).astype(np.float32)
    mask = ((Z * (Z + hh)) / (hh * hh / 4.0 + 1e-12)).astype(np.float32)
    mask_t = torch.tensor(mask, device=dev)
    nin = F.shape[1]

    mods = [nn.Linear(nin, 128), nn.Tanh()]
    for _ in range(2):
        mods += [nn.Linear(128, 128), nn.Tanh()]
    mods += [nn.Linear(128, 2)]
    net = nn.Sequential(*mods).to(dev)

    gamma = float(args.gamma0)
    state = {"gamma": gamma}

    def rebuild(g):
        A_, rhs_, ids_ = make_system(g, n2, kbot, wet, omt, dx, dz)
        AH_ = A_.conj().T.tocsr()
        ilu = spl.spilu(A_.tocsc(), drop_tol=1e-4, fill_factor=50)
        iluH = spl.spilu(AH_.tocsc(), drop_tol=1e-4, fill_factor=50)
        return A_, rhs_, AH_, ilu, iluH

    A, rhs, AH, ilu, iluH = rebuild(gamma)

    def pde_value(A_, rhs_, ilu_, psi_v):
        r = A_ @ psi_v - rhs_
        q = ilu_.solve(r)
        return float(np.mean(np.abs(q) ** 2))

    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    hist = []
    t0 = time.time()
    scale = None
    for it in range(args.steps + 1):
        if it > 0:
            opt.zero_grad()
            out = net(F)
            a = mask_t * out[:, 0]; b = mask_t * out[:, 1]
            a_np = a.detach().cpu().numpy().astype(np.complex128)
            b_np = b.detach().cpu().numpy().astype(np.complex128)
            psi_v = a_np + 1j * b_np
            r = A @ psi_v - rhs
            q = ilu.solve(r)
            if scale is None:
                scale = 1.0 / max(float(np.mean(np.abs(q) ** 2)), 1e-300)
            w = AH @ iluH.solve(q)
            wr = torch.tensor(w.real.astype(np.float32), device=dev)
            wi = torch.tensor(w.imag.astype(np.float32), device=dev)
            loss_p = 2.0 * scale * (wr * a + wi * b).sum() / n
            Lobs = (((a[obs_t] - obsRe) ** 2 + (b[obs_t] - obsIm) ** 2).sum()) / obs_den
            loss = loss_p + args.wdata * Lobs
            loss.backward(); opt.step(); sched.step()

            # γ 更新（中心差分，固定 θ）
            if (not args.fixed) and it % args.kupd == 0:
                psid = psi_v.astype(np.complex128)
                g = float(state["gamma"])
                J0 = pde_value(A, rhs, ilu, psid)
                Ap, rp, _, ip, _ = rebuild(g + args.delta)
                Am, rm, _, im, _ = rebuild(g - args.delta)
                Jp = pde_value(Ap, rp, ip, psid); Jm = pde_value(Am, rm, im, psid)
                dg = (Jp - Jm) / (2 * args.delta)
                if args.gmode == "newton":
                    d2 = (Jp - 2.0 * J0 + Jm) / (args.delta ** 2)
                    if d2 > 0 and np.isfinite(d2):
                        step = float(np.clip(-dg / d2, -args.gmax, args.gmax))
                    else:
                        step = float(np.clip(-args.egamma * dg, -0.02, 0.02))
                else:
                    step = float(np.clip(-args.egamma * dg, -0.02, 0.02))
                g_new = g + step
                state["gamma"] = g_new
                A, rhs, AH, ilu, iluH = rebuild(g_new)

        if it % 100 == 0 or it == args.steps:
            with torch.no_grad():
                out = net(F)
                a = mask_t * out[:, 0]; b = mask_t * out[:, 1]
                psi_v = a.cpu().numpy().astype(np.complex128) + 1j * b.cpu().numpy().astype(np.complex128)
                Lp = pde_value(A, rhs, ilu, psi_v) * (scale if scale else 1.0)
                Lobs_np = float((((a[obs_t] - obsRe) ** 2 + (b[obs_t] - obsIm) ** 2).sum()) / obs_den)
                rl = float(np.linalg.norm(psi_v - psi_true_v) / np.linalg.norm(psi_true_v))
                hist.append((it, state["gamma"], Lp, Lobs_np, rl))
                print(f"[{it:5d}] gamma={state['gamma']:.4f} Lp={Lp:.3e} Lobs={Lobs_np:.3e} relL2={rl:.4f} "
                      f"{time.time()-t0:.0f}s", flush=True)

    with torch.no_grad():
        out = net(F)
        psi_v = (mask_t * out[:, 0]).cpu().numpy().astype(np.complex128) + \
                1j * (mask_t * out[:, 1]).cpu().numpy().astype(np.complex128)
    tag = args.tag or f"inv_g{args.gamma0:.2f}"
    np.savez_compressed(os.path.join(RES, tag + ".npz"),
                        hist=np.array(hist), gamma_final=state["gamma"], gamma0=args.gamma0,
                        ids=ids, psi=psi_v.astype(np.complex64), obs_sel=obs_sel,
                        psi_obs=psi_obs.astype(np.complex64), wet=wet,
                        fixed=args.fixed, wdata=args.wdata)
    torch.save(net.state_dict(), os.path.join(RES, tag + "_model.pt"))
    print("saved", tag, "gamma_final", state["gamma"])


if __name__ == "__main__":
    main()