#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""02_pinn_solver.py — 频域内潮方程的 PINN 解（对照 01_fd_reference.py 的 FD 解）。

求：  (1 - N^2/w^2) Psi_xx + Psi_zz = 0   （非静压线性内潮频域方程）

坐标归一化：X = (x-x0)/L in [0,1]，Z = z/Hmax in [-1,0]
残差（乘 Hmax^2）： (1-N^2/w^2)(Hmax/L)^2 Psi_XX + Psi_ZZ
硬约束：Psi = Z*(Z+h(X)) * NN(X,Z)   -> 表底边界 Psi=0 自动满足（h=H/Hmax）
软约束：X=0 处 Psi=phi1(z)；X=1 处 Psi=0

用法: python 02_pinn_solver.py --steps 3000 --hidden 128 --layers 3
输出: results/pinn_run.npz  + results/pinn_training.png
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def load_ref():
    d = np.load(os.path.join(RES, "fd_reference_S7.npz"))
    xc = d["xc"]; zc = d["zc"]; H = d["H"]; wet = d["wet"]
    kbot = d["kbot"]; n2 = d["n2"]; phi = d["phi"]; om = float(d["om"])
    dx = float(d["dx"]); dz = float(d["dz"])
    return dict(xc=xc, zc=zc, H=H, wet=wet, kbot=kbot, n2=n2, phi=phi, om=om,
                dx=dx, dz=dz, psi_fd=d["psi"])


def mlp(inp, hidden, layers):
    mods = [nn.Linear(inp, hidden), nn.Tanh()]
    for _ in range(layers - 1):
        mods += [nn.Linear(hidden, hidden), nn.Tanh()]
    mods += [nn.Linear(hidden, 1)]
    return nn.Sequential(*mods)


class PINN(nn.Module):
    def __init__(self, hidden=128, layers=3, nfreq_x=6, nfreq_z=4):
        super().__init__()
        self.nfreq_x = nfreq_x
        self.nfreq_z = nfreq_z
        nin = 2 + 2 * nfreq_x + 2 * nfreq_z
        self.net = mlp(nin, hidden, layers)

    def forward(self, X, Z):
        feats = [X, Z]
        for k in range(1, self.nfreq_x + 1):
            feats += [torch.sin(2 * np.pi * k * X), torch.cos(2 * np.pi * k * X)]
        for k in range(1, self.nfreq_z + 1):
            feats += [torch.sin(2 * np.pi * k * Z), torch.cos(2 * np.pi * k * Z)]
        return self.net(torch.stack(feats, dim=-1))


def interp1(x, xp, fp):
    """numpy 线性插值，返回 torch 张量（x 为 np 数组）。"""
    return torch.tensor(np.interp(x, xp, fp), dtype=x.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--wb", type=float, default=100.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=0)       # 0 = 全量
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--tag", default="pinn_run")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    dev = torch.device(args.device)

    r = load_ref()
    xc, zc, H, wet, kbot = r["xc"], r["zc"], r["H"], r["wet"], r["kbot"]
    n2, phi, om, psi_fd = r["n2"], r["phi"], r["om"], r["psi_fd"]
    Hmax = float(H.max()); x0 = float(xc[0]); L = float(xc[-1] - xc[0]); om2 = om**2

    # ---- 训练点：i=1..NX-2 的湿格点 ----
    ii, kk = np.where(wet)
    keep = (ii >= 1) & (ii <= len(xc) - 2)
    ii, kk = ii[keep], kk[keep]
    Xg = torch.tensor((xc[ii] - x0) / L, dtype=torch.float32, device=dev)
    Zg = torch.tensor(zc[kk] / Hmax, dtype=torch.float32, device=dev)
    n2g = torch.tensor(n2[kk], dtype=torch.float32, device=dev)
    coef = ((1.0 - n2g / om2) * (Hmax / L) ** 2)

    # 硬约束 mask: Z*(Z+h), h=H/Hmax
    hg = torch.tensor(H[ii] / Hmax, dtype=torch.float32, device=dev)
    maskg = Zg * (Zg + hg)

    # 边界：x=0（深端 Dirichlet，phi1），x=L（浅端 0）
    kb0 = int(kbot[0]); kbn = int(kbot[-1])
    Xb0 = torch.zeros(kb0 + 1, dtype=torch.float32, device=dev)
    Zb0 = torch.tensor(zc[:kb0 + 1] / Hmax, dtype=torch.float32, device=dev)
    hb0 = torch.tensor(H[0] / Hmax, dtype=torch.float32, device=dev)
    maskb0 = Zb0 * (Zb0 + hb0)
    phib = torch.tensor(phi[:kb0 + 1], dtype=torch.float32, device=dev)

    Xb1 = torch.ones(kbn + 1, dtype=torch.float32, device=dev)
    Zb1 = torch.tensor(zc[:kbn + 1] / Hmax, dtype=torch.float32, device=dev)
    hb1 = torch.tensor(H[-1] / Hmax, dtype=torch.float32, device=dev)
    maskb1 = Zb1 * (Zb1 + hb1)

    model = PINN(args.hidden, args.layers).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    hist = {"loss": [], "pde": [], "bc": []}
    t0 = time.time()
    for it in range(args.steps):
        opt.zero_grad()
        if args.batch and args.batch < Xg.numel():
            sel = torch.randint(0, Xg.numel(), (args.batch,), device=dev)
            Xc, Zc = Xg[sel], Zg[sel]
            coefc, maskc = coef[sel], maskg[sel]
        else:
            Xc, Zc, coefc, maskc = Xg, Zg, coef, maskg
        Xg_ = Xc.clone().requires_grad_(True)
        Zg_ = Zc.clone().requires_grad_(True)
        raw = model(Xg_, Zg_).squeeze(-1)
        psi = maskc * raw
        psi_X = torch.autograd.grad(psi.sum(), Xg_, create_graph=True)[0]
        psi_Z = torch.autograd.grad(psi.sum(), Zg_, create_graph=True)[0]
        psi_XX = torch.autograd.grad(psi_X.sum(), Xg_, create_graph=True)[0]
        psi_ZZ = torch.autograd.grad(psi_Z.sum(), Zg_, create_graph=True)[0]
        res = coefc * psi_XX + psi_ZZ
        lp = (res ** 2).mean()

        p0 = maskb0 * model(Xb0, Zb0).squeeze(-1)
        p1 = maskb1 * model(Xb1, Zb1).squeeze(-1)
        lb = ((p0 - phib) ** 2).mean() + (p1 ** 2).mean()
        loss = lp + args.wb * lb
        loss.backward(); opt.step(); sched.step()

        hist["loss"].append(float(loss)); hist["pde"].append(float(lp)); hist["bc"].append(float(lb))
        if it % 500 == 0 or it == args.steps - 1:
            with torch.no_grad():
                pv = (maskg * model(Xg, Zg).squeeze(-1)).cpu().numpy()
            rl = np.linalg.norm(pv - psi_fd[ii, kk].real) / np.linalg.norm(psi_fd[ii, kk].real)
            print(f"[{it:5d}] loss={loss.item():.3e} pde={lp.item():.3e} bc={lb.item():.3e} "
                  f"relL2={rl:.4f} lr={sched.get_last_lr()[0]:.2e} {time.time()-t0:.1f}s")

    # ---- 评估：全网格预测 ----
    with torch.no_grad():
        Xall = torch.tensor((xc[ii] - x0) / L, dtype=torch.float32, device=dev)
        Zall = torch.tensor(zc[kk] / Hmax, dtype=torch.float32, device=dev)
        pred = (maskg * model(Xall, Zall).squeeze(-1)).cpu().numpy()
    truth = psi_fd[ii, kk].real

    rel = np.linalg.norm(pred - truth) / np.linalg.norm(truth)
    corr = np.corrcoef(pred, truth)[0, 1]
    print(f"\n== eval: rel L2 = {rel:.4f}, corr = {corr:.4f} ==")
    print(f"   truth rms {np.sqrt((truth**2).mean()):.4f}, pred rms {np.sqrt((pred**2).mean()):.4f}")

    np.savez_compressed(os.path.join(RES, args.tag + ".npz"),
                        pred=pred, X=Xg.cpu().numpy(), Z=Zg.cpu().numpy(),
                        ii=ii, kk=kk, hist={k: np.array(v) for k, v in hist.items()},
                        rel=rel, corr=corr)
    print("saved", os.path.join(RES, args.tag + ".npz"))


if __name__ == "__main__":
    main()