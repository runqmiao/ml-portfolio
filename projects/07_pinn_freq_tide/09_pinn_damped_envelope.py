#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""09_pinn_damped_envelope.py — 阻尼复频率 + 复 WKB 相位包络的频域内潮 PINN。

psi = exp(i*theta(X)) * w(X,Z),  theta'(X) = L*k1(x)，k1 为逐列复广义本征值（omt=om*(1+i eps)）。
代入 coef*psi_XX + psi_ZZ = 0 得
  coef*(w_XX + 2 i t w_X + (i t2 - t^2) w) + w_ZZ = 0,  t=theta', t2=theta''.
边界 X=0: w = phi1；X=1: w_X = i (c - t(1)) w, c = k1out*L。
"""
import argparse
import os
import time

import numpy as np
import scipy.linalg as sla
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
NZ = 200


def k1_columns(n2, kbot, dz, omt, om):
    """逐列复本征值（追踪模态 1）。返回 k1 (NX,)。"""
    main = -2.0 / dz ** 2 * np.ones(NZ)
    main[0] = main[-1] = -3.0 / dz ** 2
    off = 1.0 / dz ** 2 * np.ones(NZ - 1)
    D2 = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
    k1 = np.zeros(len(kbot), dtype=complex)
    lam_prev = None
    for i, kb in enumerate(kbot):
        nk = int(kb) + 1
        B = (n2[:nk] - omt ** 2) / omt ** 2
        lam, _ = sla.eig(-D2[:nk, :nk], np.diag(B))
        pos = np.where(lam.real > 0)[0]
        if lam_prev is None:
            j = pos[np.argmin(lam.real[pos])]
        else:
            j = pos[np.argmin(np.abs(lam[pos] - lam_prev))]
        lam_prev = lam[j]
        k1[i] = np.sqrt(lam[j])
    return k1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sec", default="S5")
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--kx", type=int, default=6)
    ap.add_argument("--kz", type=int, default=6)
    ap.add_argument("--wb", type=float, default=100.0)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device)

    tag_fd = f"fd_damped_{args.sec}_e{int(round(args.eps*100)):02d}"
    d = np.load(os.path.join(RES, tag_fd + ".npz"))
    xc, zc, H, wet, kbot = d["xc"], d["zc"], d["H"], d["wet"], d["kbot"]
    n2, phi, om = d["n2"], d["phi"], float(d["om"])
    k1out = complex(d["k1out"])
    psi_fd = d["psi"]
    Hmax = float(H.max())
    x0 = float(xc[0])
    L = float(xc[-1] - xc[0])
    X1 = (xc - x0) / L
    Zn = zc / Hmax
    NX, NZl = len(xc), len(zc)
    omt = om * (1.0 + 1j * args.eps)

    k1 = k1_columns(n2, kbot, float(d["dz"]), omt, om)
    tp = k1 * L                                     # theta'(X) complex
    th = np.concatenate([[0.0], np.cumsum(0.5 * (tp[1:] + tp[:-1]) * np.diff(X1))])
    tpp = np.gradient(tp, X1)
    c = k1out * L
    ceff = c - tp[-1]
    print(f"theta(1)={th[-1]:.2f}  c={c:.3f}  ceff={ceff:.3f}")

    coef = (1.0 - n2 / omt ** 2) * (Hmax / L) ** 2

    ii, kk = np.where(wet)
    keep = ii >= 1
    ii, kk = ii[keep], kk[keep]
    Xg = torch.tensor(X1[ii], dtype=torch.float32, device=dev)
    Zg = torch.tensor(Zn[kk], dtype=torch.float32, device=dev)
    hg = torch.tensor(H[ii] / Hmax, dtype=torch.float32, device=dev)
    maskg = Zg * (Zg + hg)
    coef_r_g = torch.tensor(coef.real[kk], dtype=torch.float32, device=dev)
    coef_i_g = torch.tensor(coef.imag[kk], dtype=torch.float32, device=dev)

    tr_g = torch.tensor(tp.real[ii], dtype=torch.float32, device=dev)
    ti_g = torch.tensor(tp.imag[ii], dtype=torch.float32, device=dev)
    t2r_g = torch.tensor(tpp.real[ii], dtype=torch.float32, device=dev)
    t2i_g = torch.tensor(tpp.imag[ii], dtype=torch.float32, device=dev)
    th_g = th[ii]
    truth = psi_fd[ii, kk]

    kb0 = int(kbot[0]); kbn = int(kbot[-1])
    Zb0 = torch.tensor(Zn[:kb0 + 1], dtype=torch.float32, device=dev)
    maskb0 = Zb0 * (Zb0 + float(H[0]) / Hmax)
    phi0 = phi[:kb0 + 1].astype(np.complex64)
    phib = torch.tensor(phi0.real.astype(np.float32), device=dev)
    phib_i = torch.tensor(phi0.imag.astype(np.float32), device=dev)

    Zb1 = torch.tensor(Zn[:kbn + 1], dtype=torch.float32, device=dev).requires_grad_(True)
    Xb1 = torch.ones_like(Zb1).requires_grad_(True)
    maskb1 = Zb1.detach() * (Zb1.detach() + float(H[-1]) / Hmax)
    cer, cei = float(ceff.real), float(ceff.imag)

    nin = 2 + 2 * args.kx + 2 * args.kz
    mods = [nn.Linear(nin, args.hidden), nn.Tanh()]
    for _ in range(args.layers - 1):
        mods += [nn.Linear(args.hidden, args.hidden), nn.Tanh()]
    mods += [nn.Linear(args.hidden, 2)]
    net = nn.Sequential(*mods).to(dev)

    def fwd(X, Z):
        fs = [X, Z]
        for k in range(1, args.kx + 1):
            fs += [torch.sin(2 * np.pi * k * X), torch.cos(2 * np.pi * k * X)]
        for k in range(1, args.kz + 1):
            fs += [torch.sin(2 * np.pi * k * Z), torch.cos(2 * np.pi * k * Z)]
        out = net(torch.stack(fs, dim=-1))
        return out[..., 0], out[..., 1]

    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    hcol_t = torch.tensor(H / Hmax, dtype=torch.float32, device=dev)
    Xcol_t = torch.tensor(X1, dtype=torch.float32, device=dev)

    def h_of(X):
        idx = torch.searchsorted(Xcol_t, X).clamp(1, NX - 1)
        xl = Xcol_t[idx - 1]; xr = Xcol_t[idx]
        hl = hcol_t[idx - 1]; hr = hcol_t[idx]
        return hl + (X - xl) / (xr - xl) * (hr - hl)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    def eval_rel():
        with torch.no_grad():
            aa, bb = fwd(Xg, Zg)
            wv = (maskg * aa).cpu().numpy() + 1j * (maskg * bb).cpu().numpy()
        pv = wv * np.exp(1j * th_g)
        return np.linalg.norm(pv - truth) / np.linalg.norm(truth), pv

    t0 = time.time()
    for it in range(args.steps):
        opt.zero_grad()
        sel = torch.randint(0, Xg.numel(), (args.batch,), device=dev)
        Xc = Xg[sel].clone().requires_grad_(True)
        Zc = Zg[sel].clone().requires_grad_(True)
        a, b = fwd(Xc, Zc)
        mc = Zc * (Zc + h_of(Xc))
        U, V = mc * a, mc * b
        UX = torch.autograd.grad(U.sum(), Xc, create_graph=True, retain_graph=True)[0]
        VX = torch.autograd.grad(V.sum(), Xc, create_graph=True, retain_graph=True)[0]
        UZ = torch.autograd.grad(U.sum(), Zc, create_graph=True, retain_graph=True)[0]
        VZ = torch.autograd.grad(V.sum(), Zc, create_graph=True, retain_graph=True)[0]
        UXX = torch.autograd.grad(UX.sum(), Xc, create_graph=True, retain_graph=True)[0]
        VXX = torch.autograd.grad(VX.sum(), Xc, create_graph=True, retain_graph=True)[0]
        UZZ = torch.autograd.grad(UZ.sum(), Zc, create_graph=True, retain_graph=True)[0]
        VZZ = torch.autograd.grad(VZ.sum(), Zc, create_graph=True, retain_graph=True)[0]

        tr = tr_g[sel]; ti = ti_g[sel]; t2r = t2r_g[sel]; t2i = t2i_g[sel]
        a1 = -ti; b1 = tr
        c0 = -t2i - tr ** 2 + ti ** 2
        d0 = t2r - 2 * tr * ti
        P = UXX + 2 * (a1 * UX - b1 * VX) + c0 * U - d0 * V
        Q = VXX + 2 * (b1 * UX + a1 * VX) + d0 * U + c0 * V
        cr_g = coef_r_g[sel]; ci_g = coef_i_g[sel]
        Rr = cr_g * P - ci_g * Q + UZZ
        Ri = ci_g * P + cr_g * Q + VZZ
        lp = (Rr ** 2 + Ri ** 2).mean()

        a0, b0 = fwd(torch.zeros_like(Zb0), Zb0)
        l0 = ((maskb0 * a0 - phib) ** 2 + (maskb0 * b0 - phib_i) ** 2).mean()

        a1n, b1n = fwd(Xb1, Zb1)
        U1, V1 = maskb1 * a1n, maskb1 * b1n
        U1X = torch.autograd.grad(U1.sum(), Xb1, create_graph=True, retain_graph=True)[0]
        V1X = torch.autograd.grad(V1.sum(), Xb1, create_graph=True, retain_graph=True)[0]
        l1 = ((U1X + cei * U1 + cer * V1) ** 2 + (V1X - cer * U1 + cei * V1) ** 2).mean()

        loss = lp + args.wb * (l0 + l1)
        loss.backward()
        opt.step()
        sched.step()

        if it % 500 == 0 or it == args.steps - 1:
            rl, _ = eval_rel()
            print(f"[{it:5d}] loss={loss.item():.3e} pde={lp.item():.3e} l0={l0.item():.1e} "
                  f"l1={l1.item():.1e} relL2={rl:.4f} {time.time()-t0:.0f}s", flush=True)

    rl, pv = eval_rel()
    print(f"final rel L2 = {rl:.4f}")
    tag = args.tag or f"pinn_damped_env_{args.sec}_e{int(round(args.eps*100)):02d}"
    np.savez_compressed(os.path.join(RES, tag + ".npz"), pred=pv, ii=ii, kk=kk, rel=rl,
                        eps=args.eps, sec=args.sec)
    print("saved", tag)


if __name__ == "__main__":
    main()