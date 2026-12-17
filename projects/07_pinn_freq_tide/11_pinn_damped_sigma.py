#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""11_pinn_damped_sigma.py — 阻尼复频率 + 地形追随 σ 坐标（ζ = z/H(x)）的频域内潮 PINN。

为什么换 σ 坐标：Z=z/Hmax 坐标下，浅水端的垂向波数被拉高到 Hmax/H≈22 倍（π→69 rad），
固定频率的 Fourier features 学不动；σ 坐标下模态 1 就是 sin(π(ζ+1))，频率 O(1)。

链式法则（Ψ = W(X,ζ), ζ=z/H(x)）：
    d/dx = (1/L)∂_X + a∂_ζ,  a = −ζ H_x/H,  b = aL = −ζ L H_μ  (H_μ=H_x/H)
    L²ψ_xx = W_XX + 2b W_Xζ + B2 W_ζ + b² W_ζζ,
    B2 = ζ L² (H_μ² − dH_μ/dx),   ψ_zz = W_ζζ / H²
方程：A [W_XX + 2b W_Xζ + B2 W_ζ + b² W_ζζ] + (L/H)² W_ζζ = 0,  A = 1 − n2/ω̃²
边界：X=0 W=φ1；X=1 (∂_X + b ∂_ζ)W = i c W；ζ=0,−1 用硬 mask ζ(ζ+1)。
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sec", default="S5")
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=6000)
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
    NX = len(xc)
    omt = om * (1.0 + 1j * args.eps)

    A = 1.0 - n2 / omt ** 2                                   # complex, per k
    H_mu = np.gradient(H, xc) / H                             # d lnH/dx
    dd = np.gradient(H_mu, xc)                                # d(H_mu)/dx
    c = k1out * L
    cr, ci = float(c.real), float(c.imag)

    ii, kk = np.where(wet)
    keep = ii >= 1
    ii, kk = ii[keep], kk[keep]
    Xi = X1[ii]
    zeta = zc[kk] / H[ii]
    Xg = torch.tensor(Xi, dtype=torch.float32, device=dev)
    Zg = torch.tensor(zeta, dtype=torch.float32, device=dev)
    maskg = Zg * (Zg + 1.0)

    b_np = -zeta * L * H_mu[ii]
    B2_np = zeta * L ** 2 * (H_mu[ii] ** 2 - dd[ii])
    b_g = torch.tensor(b_np, dtype=torch.float32, device=dev)
    B2_g = torch.tensor(B2_np, dtype=torch.float32, device=dev)
    ar_g = torch.tensor(A.real[kk], dtype=torch.float32, device=dev)
    ai_g = torch.tensor(A.imag[kk], dtype=torch.float32, device=dev)
    lh_g = torch.tensor((L / H[ii]) ** 2, dtype=torch.float32, device=dev)
    s_np = np.abs(A[kk]) * (1.0 + 2.0 * np.abs(b_np) + np.abs(B2_np) + b_np ** 2) + (L / H[ii]) ** 2
    s_g = torch.tensor(s_np, dtype=torch.float32, device=dev)
    truth = psi_fd[ii, kk]
    print(f"b range [{b_g.min():.1f}, {b_g.max():.1f}]  B2 range [{B2_g.min():.3g}, {B2_g.max():.3g}]"
          f"  (L/H)^2 range [{lh_g.min():.0f}, {lh_g.max():.0f}]")

    kb0 = int(kbot[0]); kbn = int(kbot[-1])
    zb0 = torch.tensor(zc[:kb0 + 1] / H[0], dtype=torch.float32, device=dev)
    maskb0 = zb0 * (zb0 + 1.0)
    phi0 = phi[:kb0 + 1].astype(np.complex64)
    phib = torch.tensor(phi0.real.astype(np.float32), device=dev)
    phib_i = torch.tensor(phi0.imag.astype(np.float32), device=dev)

    zb1 = torch.tensor(zc[:kbn + 1] / H[-1], dtype=torch.float32, device=dev).requires_grad_(True)
    Xb1 = torch.ones_like(zb1).requires_grad_(True)
    maskb1 = zb1.detach() * (zb1.detach() + 1.0)
    b_b1 = torch.tensor(-(zc[:kbn + 1] / H[-1]) * L * H_mu[-1], dtype=torch.float32, device=dev)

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
            fs += [torch.sin(np.pi * k * Z), torch.cos(np.pi * k * Z)]
        out = net(torch.stack(fs, dim=-1))
        return out[..., 0], out[..., 1]

    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    def eval_rel():
        with torch.no_grad():
            aa, bb = fwd(Xg, Zg)
            pv = (maskg * aa).cpu().numpy() + 1j * (maskg * bb).cpu().numpy()
        return np.linalg.norm(pv - truth) / np.linalg.norm(truth), pv

    t0 = time.time()
    for it in range(args.steps):
        opt.zero_grad()
        sel = torch.randint(0, Xg.numel(), (args.batch,), device=dev)
        Xc = Xg[sel].clone().requires_grad_(True)
        Zc = Zg[sel].clone().requires_grad_(True)
        a, b = fwd(Xc, Zc)
        mc = Zc * (Zc + 1.0)
        U, V = mc * a, mc * b
        UX = torch.autograd.grad(U.sum(), Xc, create_graph=True, retain_graph=True)[0]
        VX = torch.autograd.grad(V.sum(), Xc, create_graph=True, retain_graph=True)[0]
        UZ = torch.autograd.grad(U.sum(), Zc, create_graph=True, retain_graph=True)[0]
        VZ = torch.autograd.grad(V.sum(), Zc, create_graph=True, retain_graph=True)[0]
        UXX = torch.autograd.grad(UX.sum(), Xc, create_graph=True, retain_graph=True)[0]
        VXX = torch.autograd.grad(VX.sum(), Xc, create_graph=True, retain_graph=True)[0]
        UXZ = torch.autograd.grad(UX.sum(), Zc, create_graph=True, retain_graph=True)[0]
        VXZ = torch.autograd.grad(VX.sum(), Zc, create_graph=True, retain_graph=True)[0]
        UZZ = torch.autograd.grad(UZ.sum(), Zc, create_graph=True, retain_graph=True)[0]
        VZZ = torch.autograd.grad(VZ.sum(), Zc, create_graph=True, retain_graph=True)[0]

        bc = b_g[sel]; b2 = bc ** 2; B2 = B2_g[sel]
        P = UXX + 2 * bc * UXZ + B2 * UZ + b2 * UZZ
        Q = VXX + 2 * bc * VXZ + B2 * VZ + b2 * VZZ
        ar = ar_g[sel]; ai = ai_g[sel]; lh = lh_g[sel]
        Rr = ar * P - ai * Q + lh * UZZ
        Ri = ai * P + ar * Q + lh * VZZ
        lp = ((Rr ** 2 + Ri ** 2) / s_g[sel] ** 2).mean()

        a0, b0 = fwd(torch.zeros_like(zb0), zb0)
        l0 = ((maskb0 * a0 - phib) ** 2 + (maskb0 * b0 - phib_i) ** 2).mean()

        a1n, b1n = fwd(Xb1, zb1)
        U1, V1 = maskb1 * a1n, maskb1 * b1n
        U1X = torch.autograd.grad(U1.sum(), Xb1, create_graph=True, retain_graph=True)[0]
        V1X = torch.autograd.grad(V1.sum(), Xb1, create_graph=True, retain_graph=True)[0]
        U1Z = torch.autograd.grad(U1.sum(), zb1, create_graph=True, retain_graph=True)[0]
        V1Z = torch.autograd.grad(V1.sum(), zb1, create_graph=True, retain_graph=True)[0]
        Dr = U1X + b_b1 * U1Z
        Di = V1X + b_b1 * V1Z
        l1 = ((Dr + ci * U1 + cr * V1) ** 2 + (Di - cr * U1 + ci * V1) ** 2).mean()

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
    tag = args.tag or f"pinn_damped_sigma_{args.sec}_e{int(round(args.eps*100)):02d}"
    np.savez_compressed(os.path.join(RES, tag + ".npz"), pred=pv, ii=ii, kk=kk, rel=rl,
                        eps=args.eps, sec=args.sec)
    torch.save(net.state_dict(), os.path.join(RES, tag + "_model.pt"))
    print("saved", tag)


if __name__ == "__main__":
    main()