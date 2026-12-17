#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""06_pinn_damped_flat.py — 加阻尼（复频率）把频域内潮方程椭圆化，先在平底解析解上验证 PINN。

思路：频域方程 psi_zz + (1 - N^2/omega^2) psi_xx = 0 在 N>omega 时 z-双曲，
残差损失没有 coercivity（残差小 != 解对）。把 omega 换成 omega*(1+i*eps)，
系数变复数，方程变成椭圆型；解 psi = sin(pi*(Z+1)) * exp(i*k*X)，k 取 Im(k)>0 的一支
（沿 x 衰减，相当于 Rayleigh 阻尼）。若 PINN 在这个设定下收敛，再去掉解析解上真断面。

用法: python 06_pinn_damped_flat.py --eps 0.1 --steps 3000 --device mps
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
    ap.add_argument("--eps", type=float, default=0.1, help="阻尼 eps: omega_tilde = omega*(1+i*eps)")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--kx", type=int, default=6)
    ap.add_argument("--kz", type=int, default=6)
    ap.add_argument("--wb", type=float, default=100.0)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--tag", default="pinn_damped_flat")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device)

    d = np.load(os.path.join(RES, "fd_rad_S7.npz"))
    om = float(d["om"])
    xc, zc = d["xc"], d["zc"]
    Hmax = float(d["H"].max())
    x0 = float(xc[0])
    L = float(xc[-1] - xc[0])
    NX, NZ = len(xc), len(zc)
    X1 = (xc - x0) / L
    Zn = zc / Hmax

    n2 = 4e-4
    omt = om * (1.0 + 1j * args.eps)
    coef = (1.0 - n2 / omt ** 2) * (Hmax / L) ** 2
    k = (np.pi / Hmax) * omt / np.sqrt(n2 - omt ** 2)
    c = k * L  # complex (c_r + i c_i), Im>0 -> 沿 X 衰减
    cr, ci = float(c.real), float(c.imag)
    cor, coi = float(coef.real), float(coef.imag)
    print(f"eps={args.eps}  coef={coef:.4e}  kL={c:.4f}  |exp(-Im c)|@X=1 = {np.exp(-ci):.3f}")

    # 网格点（X=0 列单独做 Dirichlet，不进配点）
    XXg, ZZg = np.meshgrid(X1[1:], Zn, indexing="ij")
    Xg = torch.tensor(XXg.ravel(), dtype=torch.float32, device=dev)
    Zg = torch.tensor(ZZg.ravel(), dtype=torch.float32, device=dev)

    Zb0 = torch.tensor(Zn, dtype=torch.float32, device=dev)
    phi0 = torch.tensor(np.sin(np.pi * (Zn + 1.0)), dtype=torch.float32, device=dev)
    Zb1 = torch.tensor(Zn, dtype=torch.float32, device=dev).requires_grad_(True)
    Xb1 = torch.ones_like(Zb1).requires_grad_(True)

    nin = 2 + 2 * args.kx + 2 * args.kz
    mods = [nn.Linear(nin, args.hidden), nn.Tanh()]
    for _ in range(args.layers - 1):
        mods += [nn.Linear(args.hidden, args.hidden), nn.Tanh()]
    mods += [nn.Linear(args.hidden, 2)]
    net = nn.Sequential(*mods).to(dev)

    def fwd(X, Z):
        fs = [X, Z]
        for kk in range(1, args.kx + 1):
            fs += [torch.sin(2 * np.pi * kk * X), torch.cos(2 * np.pi * kk * X)]
        for kk in range(1, args.kz + 1):
            fs += [torch.sin(2 * np.pi * kk * Z), torch.cos(2 * np.pi * kk * Z)]
        out = net(torch.stack(fs, dim=-1))
        return out[..., 0], out[..., 1]

    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    # 解析真值
    truth = np.sin(np.pi * (Zn[None, :] + 1.0)) * np.exp(1j * c * X1[:, None])
    truth_v = truth[1:, :].ravel()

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
        UZZ = torch.autograd.grad(UZ.sum(), Zc, create_graph=True, retain_graph=True)[0]
        VZZ = torch.autograd.grad(VZ.sum(), Zc, create_graph=True, retain_graph=True)[0]
        Rr = cor * UXX - coi * VXX + UZZ
        Ri = coi * UXX + cor * VXX + VZZ
        lp = (Rr ** 2 + Ri ** 2).mean()

        a0, b0 = fwd(torch.zeros_like(Zb0), Zb0)
        m0 = Zb0 * (Zb0 + 1.0)
        l0 = ((m0 * a0 - phi0) ** 2).mean() + ((m0 * b0) ** 2).mean()

        a1, b1 = fwd(Xb1, Zb1)
        m1 = Zb1 * (Zb1 + 1.0)
        U1, V1 = m1 * a1, m1 * b1
        U1X = torch.autograd.grad(U1.sum(), Xb1, create_graph=True, retain_graph=True)[0]
        V1X = torch.autograd.grad(V1.sum(), Xb1, create_graph=True, retain_graph=True)[0]
        l1 = ((U1X + ci * U1 + cr * V1) ** 2 + (V1X - cr * U1 + ci * V1) ** 2).mean()

        loss = lp + args.wb * (l0 + l1)
        loss.backward()
        opt.step()
        sched.step()

        if it % 500 == 0 or it == args.steps - 1:
            with torch.no_grad():
                aa, bb = fwd(Xg, Zg)
                mm = Zg * (Zg + 1.0)
                pv = (mm * aa).cpu().numpy() + 1j * (mm * bb).cpu().numpy()
            rl = np.linalg.norm(pv - truth_v) / np.linalg.norm(truth_v)
            print(f"[{it:5d}] loss={loss.item():.3e} pde={lp.item():.3e} l0={l0.item():.1e} "
                  f"l1={l1.item():.1e} relL2={rl:.4f} {time.time()-t0:.0f}s", flush=True)

    with torch.no_grad():
        aa, bb = fwd(Xg, Zg)
        mm = Zg * (Zg + 1.0)
        pv = (mm * aa).cpu().numpy() + 1j * (mm * bb).cpu().numpy()
    rl = np.linalg.norm(pv - truth_v) / np.linalg.norm(truth_v)
    print(f"final rel L2 = {rl:.4f}")
    np.savez_compressed(os.path.join(RES, args.tag + ".npz"), pred=pv, truth=truth_v, rel=rl,
                        eps=args.eps, c=c, coef=coef)
    print("saved", args.tag)


if __name__ == "__main__":
    main()