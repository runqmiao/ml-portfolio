#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""41_invert_profile.py — 垂向分层的 γ(z) 反演（N²(z) → γ(z)·N²(z)，L 个节点分段线性）。

在 39 的基础上：
  - γ 从标量扩成 L 个垂向节点（k 方向等距，np.interp 线性插值到 200 层）；
  - γ 更新用 Gauss–Newton 敏感度步：
        A s_j = −(∂A/∂γ_j) ψθ + ∂b/∂γ_j   (j=1..L，∂ 用中心差分组装算子)
        δγ = argmin ||ψθ + Σ_j s_j δγ_j − ψ_obs||²  （只在 5% 观测点上，实最小二乘）
    线性化方程用 splu(A) 解；
  - 其余同 39：loss = 预条件残差 + wdata·观测项，masknorm mask，θ 用线性打分反传。

用法: python 41_invert_profile.py --layers 4 --ginit "0.65,0.75,1.25,1.35" --steps 6000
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


def make_system_vec(gvec, n2, kbot, wet, omt, dx, dz):
    """γ(z)·N² 下的离散算子 A、右端 b、未知点 ids。"""
    n2g = gvec * n2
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
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--knots", default="0,20,50,100")
    ap.add_argument("--ginit", default="0.65,0.75,1.25,1.35")
    ap.add_argument("--gtrue", default="")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wdata", type=float, default=1.0)
    ap.add_argument("--kupd", type=int, default=150)
    ap.add_argument("--delta", type=float, default=0.02)
    ap.add_argument("--gmax", type=float, default=0.15)
    ap.add_argument("--damp", type=float, default=1.0)
    ap.add_argument("--obs_frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--tag", default="inv_profile")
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

    # 相位基准（同 39）
    _, phi0 = m07.vertical_modes(n2, int(kbot[0]) + 1, dz, omt)
    j = np.argmax(np.abs(phi0)); phi0 = phi0 * np.exp(-1j * np.angle(phi0[j]))
    theta = np.angle(np.vdot(phi0, d["phi"]))
    psi_obs = d["psi"] * np.exp(-1j * theta)
    psi_true = psi_obs

    # 垂向节点：k 方向指定节点（默认 0/20/50/100，>100 层取常数延拓），线性插值到 200 层
    lod = args.layers
    knots = np.array([int(v) for v in args.knots.split(",")], dtype=int)
    gk = np.array([float(v) for v in args.ginit.split(",")], dtype=float)
    assert len(gk) == lod and len(knots) == lod, (len(gk), lod, knots)

    def gvec_of(gk_):
        return np.interp(np.arange(NZ), knots, gk_)

    if args.gtrue:
        gtrue = np.array([float(v) for v in args.gtrue.split(",")], dtype=float)
        A_t, rhs_t, ids_t = make_system_vec(gvec_of(gtrue), n2, kbot, wet, omt, dx, dz)
        psi_t = spl.spsolve(A_t, rhs_t)
        psi_obs = np.zeros((NX, NZ), dtype=complex)
        psi_obs[ids_t[:, 0], ids_t[:, 1]] = psi_t
        psi_obs[0, :int(kbot[0]) + 1] = np.nan  # x=0 边界不用
        psi_true = psi_obs
        print("truth profile", gtrue, flush=True)

    gvec = gvec_of(gk)
    A, rhs, ids = make_system_vec(gvec, n2, kbot, wet, omt, dx, dz)
    n = len(ids)
    ii, kk = ids[:, 0], ids[:, 1]

    obs_sel = rng.choice(n, size=int(args.obs_frac * n), replace=False)
    obs_sel = np.sort(obs_sel)
    psi_obs_v = psi_obs[ii, kk][obs_sel]
    obs_t = torch.tensor(obs_sel, device=dev)
    obsRe = torch.tensor(psi_obs_v.real.astype(np.float32), device=dev)
    obsIm = torch.tensor(psi_obs_v.imag.astype(np.float32), device=dev)
    obs_den = float(np.sum(np.abs(psi_obs_v) ** 2))
    psi_true_v = psi_true[ii, kk]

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

    def rebuild(gv):
        A_, rhs_, ids_ = make_system_vec(gv, n2, kbot, wet, omt, dx, dz)
        AH_ = A_.conj().T.tocsr()
        ilu = spl.spilu(A_.tocsc(), drop_tol=1e-4, fill_factor=50)
        iluH = spl.spilu(AH_.tocsc(), drop_tol=1e-4, fill_factor=50)
        return A_, rhs_, AH_, ilu, iluH

    A, rhs, AH, ilu, iluH = rebuild(gvec)

    def pde_value(A_, rhs_, ilu_, psi_v):
        r = A_ @ psi_v - rhs_
        q = ilu_.solve(r)
        return float(np.mean(np.abs(q) ** 2))

    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    hist = []
    t0 = time.time()
    scale = None
    nupd = 0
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

            # γ(z) 更新：Gauss–Newton 敏感度步（固定 θ）
            if it % args.kupd == 0:
                psid = psi_v.astype(np.complex128)
                dA_list, db_list = [], []
                for j in range(lod):
                    gp = gk.copy(); gp[j] += args.delta
                    gm = gk.copy(); gm[j] -= args.delta
                    Ap, rp, _ = make_system_vec(gvec_of(gp), n2, kbot, wet, omt, dx, dz)
                    Am, rm, _ = make_system_vec(gvec_of(gm), n2, kbot, wet, omt, dx, dz)
                    dA_list.append((Ap - Am) / (2 * args.delta))
                    db_list.append((rp - rm) / (2 * args.delta))
                lu = spl.splu(A.tocsc())
                S = np.zeros((len(obs_sel), lod), dtype=complex)
                for j in range(lod):
                    rhs_j = -(dA_list[j] @ psid - db_list[j])
                    s_j = lu.solve(rhs_j)
                    S[:, j] = s_j[obs_sel]
                r_obs = psi_obs_v - psid[obs_sel]
                Amat = np.vstack([S.real, S.imag])
                bvec = np.concatenate([r_obs.real, r_obs.imag])
                step, *_ = np.linalg.lstsq(Amat, bvec, rcond=None)
                step = np.clip(args.damp * step, -args.gmax, args.gmax)
                gk_new = gk + step
                gvec = gvec_of(gk_new)
                A, rhs, AH, ilu, iluH = rebuild(gvec)
                print(f"  [upd {nupd:3d} @ {it}] dgamma={np.round(step, 4)} gamma={np.round(gk_new, 4)}", flush=True)
                gk = gk_new
                nupd += 1

        if it % 100 == 0 or it == args.steps:
            with torch.no_grad():
                out = net(F)
                a = mask_t * out[:, 0]; b = mask_t * out[:, 1]
                psi_v = a.cpu().numpy().astype(np.complex128) + 1j * b.cpu().numpy().astype(np.complex128)
                Lp = pde_value(A, rhs, ilu, psi_v) * (scale if scale else 1.0)
                Lobs_np = float((((a[obs_t] - obsRe) ** 2 + (b[obs_t] - obsIm) ** 2).sum()) / obs_den)
                rl = float(np.linalg.norm(psi_v - psi_true_v) / np.linalg.norm(psi_true_v))
                hist.append(np.concatenate([[it], gk, [Lp, Lobs_np, rl]]))
                print(f"[{it:5d}] gamma={np.round(gk, 3)} Lp={Lp:.3e} Lobs={Lobs_np:.3e} relL2={rl:.4f} "
                      f"{time.time()-t0:.0f}s", flush=True)

    with torch.no_grad():
        out = net(F)
        psi_v = (mask_t * out[:, 0]).cpu().numpy().astype(np.complex128) + \
                1j * (mask_t * out[:, 1]).cpu().numpy().astype(np.complex128)
    np.savez_compressed(os.path.join(RES, args.tag + ".npz"),
                        hist=np.array(hist), g_final=gk, g_init=np.array([float(v) for v in args.ginit.split(",")]),
                        knots=knots, layers=lod, gvec_final=gvec, ids=ids,
                        psi=psi_v.astype(np.complex64), obs_sel=obs_sel,
                        psi_obs=psi_obs.astype(np.complex64), wet=wet, wdata=args.wdata)
    torch.save(net.state_dict(), os.path.join(RES, args.tag + "_model.pt"))
    print("saved", args.tag, "g_final", np.round(gk, 4))


if __name__ == "__main__":
    main()