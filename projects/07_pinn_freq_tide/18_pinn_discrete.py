#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""18_pinn_discrete.py — 离散残差 PINN：pde loss 用与 FD 同款的 5 点差分残差。

和 08_pinn_damped.py 的区别：
  - pde loss 不再用 autograd 的连续导数，而是：采样中心格点 (i,k)，用网络在
    5 个格点 (i,k),(i±1,k),(i,k±1) 上的取值做 5 点差分（与 07 的离散完全一致）：
        R = a[k]*(psi[i-1] - 2 psi[i] + psi[i+1]) + (psi[i,k-1] - 2 psi[i,k] + psi[i,k+1])
        a[k] = (1 - n2[k]/omt^2) * (dz/dx)^2
    边界列 i=NX-1 的行与 07 一致：R = a[k]*(psi[NX-2] + (-1 + i k1out dx) psi[NX-1]) + (垂直项)
    越界点（干点 / 上下 ghost）取 0；i=1 的左邻 = phi[k]（固定）。
  - 这样 loss=0 的点恰好是 FD 离散解。
  - 仍保留 x=0 的 Dirichlet BC（wb*l0）和可选的数据同化项（--ndata, --wd）。
用法: python 18_pinn_discrete.py --sec S5 --steps 6000 --batch 2048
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
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--tag", default="")
    ap.add_argument("--resume", default="")
    ap.add_argument("--ndata", type=int, default=0)
    ap.add_argument("--wd", type=float, default=1.0)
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
    Hmax = float(H.max()); x0 = float(xc[0]); L = float(xc[-1] - xc[0])
    dx = float(xc[1] - xc[0]); dz = float(abs(zc[1] - zc[0]))
    X1 = (xc - x0) / L; Zn = zc / Hmax
    NX, NZ = len(xc), len(zc)

    omt = om * (1.0 + 1j * args.eps)
    a_coef = (1.0 - n2 / omt ** 2) * (dz / dx) ** 2        # 离散 5 点残差的 x 系数（已除以 cz）
    g = -1.0 + 1j * k1out * dx                            # 边界列 ghosts 的系数

    ii, kk = np.where(wet)
    keep = ii >= 1
    ii, kk = ii[keep], kk[keep]
    n = len(ii)
    ID = -np.ones((NX, NZ), dtype=np.int64)
    ID[ii, kk] = np.arange(n)
    Xw = torch.tensor(X1[ii], dtype=torch.float32, device=dev)
    Zw = torch.tensor(Zn[kk], dtype=torch.float32, device=dev)
    hw = torch.tensor(H[ii] / Hmax, dtype=torch.float32, device=dev)
    mw = Zw * (Zw + hw)
    truth = psi_fd[ii, kk]

    # 五个格点的来源（-1 表示取 0）
    L_id = np.full(n, -1, dtype=np.int64); R_id = np.full(n, -1, dtype=np.int64)
    U_id = np.full(n, -1, dtype=np.int64); D_id = np.full(n, -1, dtype=np.int64)
    Lc = np.zeros(n, dtype=np.complex128)      # i==1 的左邻常数（phi）
    isb = (ii == NX - 1)
    for j in range(n):
        i, k = int(ii[j]), int(kk[j])
        if i == 1:
            if k <= kbot[0]:
                Lc[j] = phi[k]
        elif wet[i - 1, k]:
            L_id[j] = ID[i - 1, k]
        if i < NX - 1 and wet[i + 1, k]:
            R_id[j] = ID[i + 1, k]
        if k > 0:
            U_id[j] = ID[i, k - 1]
        if k < kbot[i]:
            D_id[j] = ID[i, k + 1]
    L_id_t = torch.tensor(L_id, device=dev); R_id_t = torch.tensor(R_id, device=dev)
    U_id_t = torch.tensor(U_id, device=dev); D_id_t = torch.tensor(D_id, device=dev)
    Lc_r = torch.tensor(Lc.real.astype(np.float32), device=dev)
    Lc_i = torch.tensor(Lc.imag.astype(np.float32), device=dev)
    lcmask = torch.tensor(np.abs(Lc) > 0, device=dev)
    isb_t = torch.tensor(isb, device=dev)
    topg_t = torch.tensor(kk == 0, device=dev)          # 上 ghost: psi_ghost = -psi_c (Dirichlet 在 z=0)
    botg_t = torch.tensor(kk == kbot[ii], device=dev)   # 下 ghost: 同, Dirichlet 在底 */}

    ak_r = torch.tensor(a_coef.real[kk].astype(np.float32), device=dev)
    ak_i = torch.tensor(a_coef.imag[kk].astype(np.float32), device=dev)
    gr, gi = float(g.real), float(g.imag)

    nd = args.ndata
    if nd > 0:
        rng = np.random.RandomState(123)
        dsel_np = rng.choice(n, size=nd, replace=False)
        dsel = torch.tensor(dsel_np, device=dev)
        td_r = torch.tensor(truth[dsel_np].real.astype(np.float32), device=dev)
        td_i = torch.tensor(truth[dsel_np].imag.astype(np.float32), device=dev)

    # x=0 的 Dirichlet BC
    kb0 = int(kbot[0])
    Zb0 = torch.tensor(Zn[:kb0 + 1], dtype=torch.float32, device=dev)
    maskb0 = Zb0 * (Zb0 + float(H[0]) / Hmax)
    phi0 = phi[:kb0 + 1].astype(np.complex64)
    phib = torch.tensor(phi0.real.astype(np.float32), device=dev)
    phib_i = torch.tensor(phi0.imag.astype(np.float32), device=dev)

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

    def eval_pred():
        with torch.no_grad():
            pa, pb = fwd(Xw, Zw)
            return (mw * pa).cpu().numpy() + 1j * (mw * pb).cpu().numpy()

    def report(it, loss, lp, l0, t0):
        pv = eval_pred()
        rl = np.linalg.norm(pv - truth) / np.linalg.norm(truth)
        print(f"[{it:5d}] loss={loss:.3e} pde={lp:.3e} l0={l0:.1e} relL2={rl:.4f} "
              f"{time.time()-t0:.0f}s", flush=True)
        return rl

    t0 = time.time()
    for it in range(args.steps):
        opt.zero_grad()
        sel = torch.randint(0, n, (args.batch,), device=dev)
        ids = torch.stack([sel, L_id_t[sel], R_id_t[sel], U_id_t[sel], D_id_t[sel]])  # (5,B)
        valid = ids >= 0
        safe = ids.clamp(min=0)
        X5 = Xw[safe]; Z5 = Zw[safe]
        a5, b5 = fwd(X5.reshape(-1), Z5.reshape(-1))
        m5 = (mw[safe] * valid.float()).reshape(-1)
        p5r = (m5 * a5).reshape(5, -1)
        p5i = (m5 * b5).reshape(5, -1)
        cr, ci = p5r[0], p5i[0]
        # i==1 的左邻 = phi 常数（覆盖）
        lc = lcmask[sel]
        lr_ = torch.where(lc, Lc_r[sel], p5r[1])
        li_ = torch.where(lc, Lc_i[sel], p5i[1])
        rr, ri = p5r[2], p5i[2]
        ur = torch.where(topg_t[sel], -cr, p5r[3])
        ui = torch.where(topg_t[sel], -ci, p5i[3])
        dr = torch.where(botg_t[sel], -cr, p5r[4])
        di = torch.where(botg_t[sel], -ci, p5i[4])
        bnd = isb_t[sel]
        # x 部分：内部 l - 2c + r；边界列 l + (-1 + i g) c
        txr = torch.where(bnd, lr_ + (gr * cr - gi * ci), lr_ - 2 * cr + rr)
        txi = torch.where(bnd, li_ + (gr * ci + gi * cr), li_ - 2 * ci + ri)
        tzr = ur - 2 * cr + dr
        tzi = ui - 2 * ci + di
        ar, ai = ak_r[sel], ak_i[sel]
        Rr = ar * txr - ai * txi + tzr
        Ri = ai * txr + ar * txi + tzi
        lp = (Rr ** 2 + Ri ** 2).mean()

        a0, b0 = fwd(torch.zeros_like(Zb0), Zb0)
        l0 = ((maskb0 * a0 - phib) ** 2 + (maskb0 * b0 - phib_i) ** 2).mean()
        loss = lp + args.wb * l0
        if nd > 0:
            ad, bd = fwd(Xw[dsel], Zw[dsel])
            ld = ((mw[dsel] * ad - td_r) ** 2 + (mw[dsel] * bd - td_i) ** 2).mean()
            loss = loss + args.wd * ld
        loss.backward()
        opt.step()
        sched.step()

        if it % 500 == 0 or it == args.steps - 1:
            report(it, loss.item(), lp.item(), l0.item(), t0)

    pv = eval_pred()
    rl = np.linalg.norm(pv - truth) / np.linalg.norm(truth)
    print(f"final rel L2 = {rl:.4f}")
    tag = args.tag or f"pinn_disc_{args.sec}_e{int(round(args.eps*100)):02d}"
    np.savez_compressed(os.path.join(RES, tag + ".npz"), pred=pv, ii=ii, kk=kk, rel=rl,
                        eps=args.eps, sec=args.sec)
    torch.save(net.state_dict(), os.path.join(RES, tag + "_model.pt"))
    print("saved", tag)


if __name__ == "__main__":
    main()