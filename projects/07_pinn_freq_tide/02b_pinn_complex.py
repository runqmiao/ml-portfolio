#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""02b_pinn_complex.py — 复振幅 PINN：频域内潮方程 + 浅端辐射条件。

方程： (1 - N^2/w^2)(Hmax/L)^2 Psi_XX + Psi_ZZ = 0   （复 Psi = Psi_r + i Psi_i）
硬约束： Psi = Z(Z+h(X)) * NN(X,Z)   （表底 Psi=0）
软约束： X=0: Psi = phi1(Z)（实）
         X=1: Psi_X = i (k1out*L) Psi   （一阶辐射，向 +x 出射）
对照： results/fd_rad_S7.npz

用法: python 02b_pinn_complex.py --steps 6000 --batch 4096 --device mps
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
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--kx", type=int, default=10)
    ap.add_argument("--kz", type=int, default=6)
    ap.add_argument("--wb", type=float, default=100.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--tag", default="pinn_rad_run")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = torch.device(args.device)

    d = np.load(os.path.join(RES, "fd_rad_S7.npz"))
    xc, zc, H, wet, kbot = d["xc"], d["zc"], d["H"], d["wet"], d["kbot"]
    n2, phi, om, dx, dz = d["n2"], d["phi"], float(d["om"]), float(d["dx"]), float(d["dz"])
    k1out = float(d["k1out"]); psi_fd = d["psi"]
    NX = len(xc); Hmax = float(H.max()); x0 = float(xc[0]); L = float(xc[-1] - xc[0])
    om2 = om ** 2; crad = k1out * L

    ii, kk = np.where(wet)
    keep = ii >= 1
    ii, kk = ii[keep], kk[keep]
    Xg = torch.tensor((xc[ii] - x0) / L, dtype=torch.float32, device=dev)
    Zg = torch.tensor(zc[kk] / Hmax, dtype=torch.float32, device=dev)
    n2g = torch.tensor(n2[kk], dtype=torch.float32, device=dev)
    coef = ((1.0 - n2g / om2) * (Hmax / L) ** 2)
    hg = torch.tensor(H[ii] / Hmax, dtype=torch.float32, device=dev)
    maskg = Zg * (Zg + hg)

    kb0 = int(kbot[0]); kbn = int(kbot[-1])
    Xb0 = torch.zeros(kb0 + 1, dtype=torch.float32, device=dev)
    Zb0 = torch.tensor(zc[:kb0 + 1] / Hmax, dtype=torch.float32, device=dev)
    maskb0 = Zb0 * (Zb0 + float(H[0]) / Hmax)
    phib = torch.tensor(phi[:kb0 + 1], dtype=torch.float32, device=dev)

    Xb1 = torch.ones(kbn + 1, dtype=torch.float32, device=dev).requires_grad_(True)
    Zb1 = torch.tensor(zc[:kbn + 1] / Hmax, dtype=torch.float32, device=dev).requires_grad_(True)
    zb1n = (zc[:kbn + 1] / Hmax).astype(np.float32)
    maskb1 = torch.tensor(zb1n * (zb1n + float(H[-1]) / Hmax), dtype=torch.float32, device=dev)  # 不带梯度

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
    truth_flat = psi_fd[ii, kk]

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

        # 左端 Dirichlet
        a0, b0 = fwd(Xb0, Zb0)
        l0 = ((maskb0 * a0 - phib) ** 2).mean() + ((maskb0 * b0) ** 2).mean()

        # 右端辐射
        a1, b1 = fwd(Xb1, Zb1)
        r1, i1 = maskb1 * a1, maskb1 * b1
        r1X = torch.autograd.grad(r1.sum(), Xb1, create_graph=True, retain_graph=True)[0]
        i1X = torch.autograd.grad(i1.sum(), Xb1, create_graph=True, retain_graph=True)[0]
        # dPsi/dX = i c Psi  ->  rX = -c i , iX = c r
        l1 = ((r1X + crad * i1) ** 2 + (i1X - crad * r1) ** 2).mean()

        loss = lp + args.wb * (l0 + l1)
        loss.backward(); opt.step(); sched.step()

        if it % 500 == 0 or it == args.steps - 1:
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
    np.savez_compressed(os.path.join(RES, args.tag + ".npz"), pred=pv, ii=ii, kk=kk, rel=rl)
    print("saved", args.tag)


if __name__ == "__main__":
    main()