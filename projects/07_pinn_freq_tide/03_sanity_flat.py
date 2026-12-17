#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""03_sanity_flat.py — 平板等深 + 常 N^2 的解析解 sanity check，验证复振幅 PINN 代码本身。

解析解： psi(X,Z) = sin(pi*(Z+1)) * exp(i*k1*L*X),  H=Hmax 常数
        k1 = pi / (H * sqrt(N^2/om^2 - 1))
约束同 02b：X=0 Dirichlet、X=1 一阶辐射、Z=0 与 Z=-1 硬 mask。
用法: python 03_sanity_flat.py --steps 1500 --batch 4096 --device mps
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
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--kx", type=int, default=6)
    ap.add_argument("--kz", type=int, default=6)
    ap.add_argument("--wb", type=float, default=100.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--n2", type=float, default=4e-4)
    ap.add_argument("--tag", default="pinn_flat_sanity")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = torch.device(args.device)

    d = np.load(os.path.join(RES, "fd_rad_S7.npz"))
    om, dz, dx = float(d["om"]), float(d["dz"]), float(d["dx"])
    Hmax = float(d["H"].max()); L = float(d["xc"][-1] - d["xc"][0])
    NX, NZ = 83, 200
    om2 = om ** 2

    k1 = np.pi / (Hmax * np.sqrt(args.n2 / om2 - 1.0))
    crad = k1 * L
    print(f"flat: Hmax={Hmax:.1f} N2={args.n2:.1e} k1={k1:.4e} k1*L={crad:.3f}")

    Xn = np.linspace(0.0, 1.0, NX)
    Zn = np.linspace(-1.0, 0.0, NZ)
    XX, ZZ = np.meshgrid(Xn, Zn, indexing="ij")
    phi_ex = np.sin(np.pi * (ZZ + 1.0))
    psi_ex = phi_ex * (np.cos(crad * XX) + 1j * np.sin(crad * XX))

    Xg = torch.tensor(XX.ravel(), dtype=torch.float32, device=dev)
    Zg = torch.tensor(ZZ.ravel(), dtype=torch.float32, device=dev)
    maskg = Zg * (Zg + 1.0)
    coef = torch.full_like(Xg, (1.0 - args.n2 / om2) * (Hmax / L) ** 2)
    truth_flat = psi_ex.ravel()

    Zb = torch.tensor(Zn, dtype=torch.float32, device=dev)
    Xb0 = torch.zeros_like(Zb)
    maskb = (Zb * (Zb + 1.0)).detach()
    phib = torch.tensor(phi_ex[0], dtype=torch.float32, device=dev)
    Xb1 = torch.ones_like(Zb).requires_grad_(True)
    Zb1 = Zb.clone().requires_grad_(True)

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
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    t0 = time.time()
    for it in range(args.steps):
        opt.zero_grad()
        sel = torch.randint(0, Xg.numel(), (args.batch,), device=dev)
        Xc = Xg[sel].clone().requires_grad_(True)
        Zc = Zg[sel].clone().requires_grad_(True)
        a, b = fwd(Xc, Zc)
        mc = maskg[sel]
        pr, pi = mc * a, mc * b
        prX = torch.autograd.grad(pr.sum(), Xc, create_graph=True, retain_graph=True)[0]
        piX = torch.autograd.grad(pi.sum(), Xc, create_graph=True, retain_graph=True)[0]
        prZ = torch.autograd.grad(pr.sum(), Zc, create_graph=True, retain_graph=True)[0]
        piZ = torch.autograd.grad(pi.sum(), Zc, create_graph=True, retain_graph=True)[0]
        prXX = torch.autograd.grad(prX.sum(), Xc, create_graph=True, retain_graph=True)[0]
        piXX = torch.autograd.grad(piX.sum(), Xc, create_graph=True, retain_graph=True)[0]
        prZZ = torch.autograd.grad(prZ.sum(), Zc, create_graph=True, retain_graph=True)[0]
        piZZ = torch.autograd.grad(piZ.sum(), Zc, create_graph=True, retain_graph=True)[0]
        cf = coef[sel]
        lp = ((cf * prXX + prZZ) ** 2).mean() + ((cf * piXX + piZZ) ** 2).mean()

        a0, b0 = fwd(Xb0, Zb)
        l0 = ((maskb * a0 - phib) ** 2).mean() + ((maskb * b0) ** 2).mean()

        a1, b1 = fwd(Xb1, Zb1)
        r1, i1 = maskb * a1, maskb * b1
        r1X = torch.autograd.grad(r1.sum(), Xb1, create_graph=True, retain_graph=True)[0]
        i1X = torch.autograd.grad(i1.sum(), Xb1, create_graph=True, retain_graph=True)[0]
        l1 = ((r1X + crad * i1) ** 2 + (i1X - crad * r1) ** 2).mean()

        loss = lp + args.wb * (l0 + l1)
        loss.backward(); opt.step(); sched.step()

        if it % 250 == 0 or it == args.steps - 1:
            with torch.no_grad():
                aa, bb = fwd(Xg, Zg)
                pv = (maskg * aa).cpu().numpy() + 1j * (maskg * bb).cpu().numpy()
            rl = np.linalg.norm(pv - truth_flat) / np.linalg.norm(truth_flat)
            print(f"[{it:5d}] loss={loss.item():.3e} pde={lp.item():.3e} l0={l0.item():.2e} l1={l1.item():.2e} "
                  f"relL2={rl:.4f} {time.time()-t0:.0f}s")

    with torch.no_grad():
        aa, bb = fwd(Xg, Zg)
        pv = (maskg * aa).cpu().numpy() + 1j * (maskg * bb).cpu().numpy()
    rl = np.linalg.norm(pv - truth_flat) / np.linalg.norm(truth_flat)
    print(f"final rel L2 = {rl:.4f}")
    np.savez_compressed(os.path.join(RES, args.tag + ".npz"), pred=pv.reshape(NX, NZ),
                        truth=psi_ex, X=XX, Z=ZZ, rel=rl, crad=crad, k1=k1)
    print("saved", args.tag)


if __name__ == "__main__":
    main()