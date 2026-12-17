#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""08_pinn_damped.py — 复频率（阻尼）版频域内潮 PINN，任意断面。

数据：results/fd_damped_{SEC}_e{XX}.npz（07_fd_damped.py 生成）。
方程（无量纲 X=(x-x0)/L, Z=z/Hmax）：
    coef*(U_XX + i V_XX) + (U_ZZ + i V_ZZ) = 0,  coef = (1 - n2/omt^2)*(Hmax/L)^2 复数
边界：X=0 psi=phi1; X=1 dpsi/dX = i*c*psi, c=k1out*L 复数; z 方向硬 mask Z(Z+h)。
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
    ap.add_argument("--resume", default="", help="path to saved model .pt")
    ap.add_argument("--ndata", type=int, default=0, help="稀疏监督点数（数据同化式 PINN）")
    ap.add_argument("--wd", type=float, default=1.0)
    ap.add_argument("--normbc", type=int, default=0,
                    help="1=相对（归一化）辐射边界条件: |dX psi - i c psi|^2/|psi|^2/|c|^2")
    ap.add_argument("--bc1", default="cont", choices=["cont", "disc"],
                    help="X=1 辐射 BC：cont=连续导数；disc=与 FD 离散一致的向后差分")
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
    NX, NZ = len(xc), len(zc)

    omt = om * (1.0 + 1j * args.eps)
    coef = (1.0 - n2 / omt ** 2) * (Hmax / L) ** 2          # complex, per k
    c = k1out * L
    cr, ci = float(c.real), float(c.imag)
    cor = torch.tensor(coef.real, dtype=torch.float32, device=dev)
    coi = torch.tensor(coef.imag, dtype=torch.float32, device=dev)

    ii, kk = np.where(wet)
    keep = ii >= 1
    ii, kk = ii[keep], kk[keep]
    Xg = torch.tensor(X1[ii], dtype=torch.float32, device=dev)
    Zg = torch.tensor(Zn[kk], dtype=torch.float32, device=dev)
    hg = torch.tensor(H[ii] / Hmax, dtype=torch.float32, device=dev)
    maskg = Zg * (Zg + hg)
    coef_r_g = torch.tensor(coef.real[kk], dtype=torch.float32, device=dev)
    coef_i_g = torch.tensor(coef.imag[kk], dtype=torch.float32, device=dev)
    truth = psi_fd[ii, kk]
    nd = args.ndata
    if nd > 0:
        rng = np.random.RandomState(123)
        dsel_np = rng.choice(Xg.numel(), size=nd, replace=False)
        dsel = torch.tensor(dsel_np, device=dev)
        Xd, Zd, md = Xg[dsel], Zg[dsel], maskg[dsel]
        td_r = torch.tensor(truth[dsel_np].real.astype(np.float32), device=dev)
        td_i = torch.tensor(truth[dsel_np].imag.astype(np.float32), device=dev)

    kb0 = int(kbot[0]); kbn = int(kbot[-1])
    Zb0 = torch.tensor(Zn[:kb0 + 1], dtype=torch.float32, device=dev)
    maskb0 = Zb0 * (Zb0 + float(H[0]) / Hmax)
    phi0 = phi[:kb0 + 1].astype(np.complex64)
    phib = torch.tensor(phi0.real.astype(np.float32), dtype=torch.float32, device=dev)
    phib_i = torch.tensor(phi0.imag.astype(np.float32), dtype=torch.float32, device=dev)

    Zb1 = torch.tensor(Zn[:kbn + 1], dtype=torch.float32, device=dev).requires_grad_(True)
    Xb1 = torch.ones_like(Zb1).requires_grad_(True)
    maskb1 = Zb1.detach() * (Zb1.detach() + float(H[-1]) / Hmax)
    if args.bc1 == "disc":
        hdx = 1.0 / (NX - 1)
        X2b = Xb1.detach() - hdx
        Z2b = Zb1.detach()
        maskb2 = Z2b * (Z2b + float(H[-2]) / Hmax)

    nin = 2 + 2 * args.kx + 2 * args.kz
    mods = [nn.Linear(nin, args.hidden), nn.Tanh()]
    for _ in range(args.layers - 1):
        mods += [nn.Linear(args.hidden, args.hidden), nn.Tanh()]
    mods += [nn.Linear(args.hidden, 2)]
    net = nn.Sequential(*mods).to(dev)
    if args.resume:
        net.load_state_dict(torch.load(args.resume, map_location=dev))
        print("resumed from", args.resume)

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

    hcol_t = torch.tensor(H / Hmax, dtype=torch.float32, device=dev)
    Xcol_t = torch.tensor(X1, dtype=torch.float32, device=dev)

    def h_of(X):
        idx = torch.searchsorted(Xcol_t, X).clamp(1, NX - 1)
        xl = Xcol_t[idx - 1]; xr = Xcol_t[idx]
        hl = hcol_t[idx - 1]; hr = hcol_t[idx]
        return hl + (X - xl) / (xr - xl) * (hr - hl)

    def report(it, loss, lp, l0, l1, t0):
        with torch.no_grad():
            aa, bb = fwd(Xg, Zg)
            pv = (maskg * aa).cpu().numpy() + 1j * (maskg * bb).cpu().numpy()
            a1_, b1_ = fwd(Xb1.detach(), Zb1.detach())
            ampb = float((maskb1 * torch.sqrt(a1_ ** 2 + b1_ ** 2)).mean())
        rl = np.linalg.norm(pv - truth) / np.linalg.norm(truth)
        print(f"[{it:5d}] loss={loss:.3e} pde={lp:.3e} l0={l0:.1e} l1={l1:.1e} "
              f"amp1={ampb:.3f} relL2={rl:.4f} {time.time()-t0:.0f}s", flush=True)
        return rl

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
        cr_g = coef_r_g[sel]; ci_g = coef_i_g[sel]
        Rr = cr_g * UXX - ci_g * VXX + UZZ
        Ri = ci_g * UXX + cr_g * VXX + VZZ
        lp = (Rr ** 2 + Ri ** 2).mean()

        a0, b0 = fwd(torch.zeros_like(Zb0), Zb0)
        l0 = ((maskb0 * a0 - phib) ** 2 + (maskb0 * b0 - phib_i) ** 2).mean()

        a1, b1 = fwd(Xb1, Zb1)
        U1, V1 = maskb1 * a1, maskb1 * b1
        if args.bc1 == "disc":
            a2, b2 = fwd(X2b, Z2b)
            U1X = (U1 - maskb2 * a2) / hdx
            V1X = (V1 - maskb2 * b2) / hdx
        else:
            U1X = torch.autograd.grad(U1.sum(), Xb1, create_graph=True, retain_graph=True)[0]
            V1X = torch.autograd.grad(V1.sum(), Xb1, create_graph=True, retain_graph=True)[0]
        l1_abs = ((U1X + ci * U1 + cr * V1) ** 2 + (V1X - cr * U1 + ci * V1) ** 2).mean()
        if args.normbc:
            # 相对辐射条件: 除以 |psi|^2 再除以 |c|^2，幅值坍缩不再"白拿"小残差
            l1 = (l1_abs / (U1 ** 2 + V1 ** 2 + 1e-10).mean()) / (cr ** 2 + ci ** 2 + 1.0)
        else:
            l1 = l1_abs

        loss = lp + args.wb * (l0 + l1)
        if nd > 0:
            ad, bd = fwd(Xd, Zd)
            ld = ((md * ad - td_r) ** 2 + (md * bd - td_i) ** 2).mean()
            loss = loss + args.wd * ld
        loss.backward()
        opt.step()
        sched.step()

        if it % 500 == 0 or it == args.steps - 1:
            report(it, loss.item(), lp.item(), l0.item(), l1.item(), t0)

    with torch.no_grad():
        aa, bb = fwd(Xg, Zg)
        pv = (maskg * aa).cpu().numpy() + 1j * (maskg * bb).cpu().numpy()
    rl = np.linalg.norm(pv - truth) / np.linalg.norm(truth)
    print(f"final rel L2 = {rl:.4f}")
    tag = args.tag or f"pinn_damped_{args.sec}_e{int(round(args.eps*100)):02d}"
    np.savez_compressed(os.path.join(RES, tag + ".npz"), pred=pv, ii=ii, kk=kk, rel=rl,
                        eps=args.eps, sec=args.sec)
    torch.save(net.state_dict(), os.path.join(RES, tag + "_model.pt"))
    print("saved", tag)


if __name__ == "__main__":
    main()