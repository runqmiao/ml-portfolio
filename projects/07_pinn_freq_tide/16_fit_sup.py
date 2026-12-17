#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""16_fit_sup.py — 纯监督拟合 FD 参考解（检验网络表达能力 / 给 08 做 warm start）。

和 08 相同的网络结构（Fourier features kx=kz=6, 128×3 tanh, 输出 2 通道 × mask）。
用法: python 16_fit_sup.py --sec S5refx4z2 --steps 4000 --tag pinn_sup_refx4z2
输出: results/{tag}.npz（pred,ii,kk,rel,sec），results/{tag}_model.pt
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
    ap.add_argument("--sec", default="S5refx4z2")
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--kx", type=int, default=6)
    ap.add_argument("--kz", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--tag", default="pinn_sup_refx4z2")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device)

    d = np.load(os.path.join(RES, f"fd_damped_{args.sec}_e{int(round(args.eps*100)):02d}.npz"))
    xc, zc, H, wet, kbot = d["xc"], d["zc"], d["H"], d["wet"], d["kbot"]
    psi_fd = d["psi"]
    Hmax = float(H.max()); x0 = float(xc[0]); L = float(xc[-1] - xc[0])
    X1 = (xc - x0) / L; Zn = zc / Hmax

    ii, kk = np.where(wet)
    keep = ii >= 1
    ii, kk = ii[keep], kk[keep]
    Xg = torch.tensor(X1[ii], dtype=torch.float32, device=dev)
    Zg = torch.tensor(Zn[kk], dtype=torch.float32, device=dev)
    mg = Zg * (Zg + torch.tensor(H[ii] / Hmax, dtype=torch.float32, device=dev))
    truth = psi_fd[ii, kk]
    tr = torch.tensor(truth.real.astype(np.float32), device=dev)
    ti = torch.tensor(truth.imag.astype(np.float32), device=dev)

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
    n = Xg.numel()
    t0 = time.time()
    for it in range(args.steps):
        sel = torch.randint(0, n, (args.batch,), device=dev)
        a, b = fwd(Xg[sel], Zg[sel])
        m = mg[sel]
        loss = ((m * a - tr[sel]) ** 2 + (m * b - ti[sel]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 500 == 0 or it == args.steps - 1:
            with torch.no_grad():
                pa, pb = fwd(Xg, Zg)
                pv = (mg * pa).cpu().numpy() + 1j * (mg * pb).cpu().numpy()
            rl = np.linalg.norm(pv - truth) / np.linalg.norm(truth)
            print(f"[{it:5d}] loss={loss.item():.3e} relL2={rl:.4f} {time.time()-t0:.0f}s", flush=True)

    with torch.no_grad():
        pa, pb = fwd(Xg, Zg)
        pv = (mg * pa).cpu().numpy() + 1j * (mg * pb).cpu().numpy()
    rl = np.linalg.norm(pv - truth) / np.linalg.norm(truth)
    print(f"final rel L2 = {rl:.4f}")
    np.savez_compressed(os.path.join(RES, args.tag + ".npz"), pred=pv, ii=ii, kk=kk,
                        rel=rl, eps=args.eps, sec=args.sec)
    torch.save(net.state_dict(), os.path.join(RES, args.tag + "_model.pt"))
    print("saved", args.tag)


if __name__ == "__main__":
    main()