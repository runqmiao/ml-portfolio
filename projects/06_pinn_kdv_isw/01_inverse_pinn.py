#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""01_inverse_pinn.py — 复现 arXiv:2506.14236 的 KdV 内孤立波 PINN 反问题（Case b）。

两层流体 KdV（论文 Eq.1-2，h2=1, rho1=1, rho2=rho, h1=r*h2）:
    eta_t + c0 eta_x + c1 eta eta_x + c2 eta_xxx = 0
    c0 = sqrt(g h1 h2 (1-rho)/(h2 + rho h1))
    c1 = -(3 c0/2) (rho h1^2 - h2^2)/(rho h2 h1^2 + h1 h2^2)
    c2 = (c0/6) (rho h2^2 h1 + h1^2 h2)/(rho h1 + h2)
解析解（论文 Eq.4-5）: eta = a sech^2((x-c t)/lam), lam=sqrt(12 c2/(a c1)), c=c0+a c1/3

数据: h2=1, h1/h2=4.13, rho=0.977, a=-0.77; x∈[-20,20] 256 点 × t∈[0,4] 201 点 (51456)
待估: r=h1/h2 与 rho; 网络 4x20 tanh; w_pde/w_bc/w_data = 0.1/1/10; 25000 步

用法: python 01_inverse_pinn.py --steps 25000 --device mps --tag inv_caseb
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

G = 9.81
H2 = 1.0
A_TRUE = -0.77
R_TRUE = 4.13
RHO_TRUE = 0.977


def coeffs(r, rho):
    """r = h1/h2, rho = rho2/rho1 (rho1=1, h2=1). 返回 (c0, c1, c2) 的可微张量。"""
    h1 = r * H2
    c0 = torch.sqrt(G * h1 * H2 * (1.0 - rho) / (H2 + rho * h1))
    c1 = -1.5 * c0 * (rho * h1 ** 2 - H2 ** 2) / (rho * H2 * h1 ** 2 + h1 * H2 ** 2)
    c2 = c0 / 6.0 * (rho * H2 ** 2 * h1 + h1 ** 2 * H2) / (rho * h1 + H2)
    return c0, c1, c2


def exact_solution(x, t, r, rho, a=A_TRUE):
    h1 = r * H2
    c0 = np.sqrt(G * h1 * H2 * (1.0 - rho) / (H2 + rho * h1))
    c1 = -1.5 * c0 * (rho * h1 ** 2 - H2 ** 2) / (rho * H2 * h1 ** 2 + h1 * H2 ** 2)
    c2 = c0 / 6.0 * (rho * H2 ** 2 * h1 + h1 ** 2 * H2) / (rho * h1 + H2)
    lam = np.sqrt(12.0 * c2 / (a * c1))
    c = c0 + a * c1 / 3.0
    return a / np.cosh((x - c * t) / lam) ** 2, lam, c, c0, c1, c2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=25000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=20)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--bdata", type=int, default=2048)
    ap.add_argument("--bpde", type=int, default=2048)
    ap.add_argument("--bbc", type=int, default=256)
    ap.add_argument("--w_pde", type=float, default=0.1)
    ap.add_argument("--w_bc", type=float, default=1.0)
    ap.add_argument("--w_data", type=float, default=10.0)
    ap.add_argument("--nx", type=int, default=256, help="数据空间点数（做 nx=5/1 稀疏实验用）")
    ap.add_argument("--nt", type=int, default=201)
    ap.add_argument("--r_init", type=float, default=2.0)
    ap.add_argument("--rho_init", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--tag", default="inv_caseb")
    ap.add_argument("--log_every", type=int, default=1000)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = torch.device(args.device)

    # 数据
    nd_x = args.nx
    if args.nx == 1:
        xd = np.array([0.0])
    else:
        xd = np.linspace(-20.0, 20.0, nd_x)
    td = np.linspace(0.0, 4.0, args.nt)
    Xd, Td = np.meshgrid(xd, td, indexing="ij")
    eta_d, lam, c, c0, c1, c2 = exact_solution(Xd, Td, R_TRUE, RHO_TRUE)
    print(f"true: lam={lam:.4f} c={c:.4f} c0={c0:.4f} c1={c1:.4f} c2={c2:.4f}  Nd={Xd.size}")
    Xd = torch.tensor(Xd.ravel(), dtype=torch.float32, device=dev)
    Td = torch.tensor(Td.ravel(), dtype=torch.float32, device=dev)
    Ed = torch.tensor(eta_d.ravel(), dtype=torch.float32, device=dev)

    mods = [nn.Linear(2, args.hidden), nn.Tanh()]
    for _ in range(args.layers - 1):
        mods += [nn.Linear(args.hidden, args.hidden), nn.Tanh()]
    mods += [nn.Linear(args.hidden, 1)]
    net = nn.Sequential(*mods).to(dev)

    p_r = nn.Parameter(torch.tensor(float(np.log(np.expm1(args.r_init)))))
    p_rho = nn.Parameter(torch.tensor(float(np.log(args.rho_init / (1 - args.rho_init)))))
    opt = torch.optim.Adam(list(net.parameters()) + [p_r, p_rho], lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-4)

    def fwd(x, t):
        z = torch.stack([x / 20.0, t / 4.0], dim=-1)
        return net(z).squeeze(-1)

    hist = []
    t0 = time.time()
    for it in range(args.steps):
        opt.zero_grad()
        r = F.softplus(p_r)
        rho = torch.sigmoid(p_rho)
        c0t, c1t, c2t = coeffs(r, rho)

        # PDE 残差
        xc = (torch.rand(args.bpde, device=dev) * 40.0 - 20.0).requires_grad_(True)
        tc = (torch.rand(args.bpde, device=dev) * 4.0).requires_grad_(True)
        eta = fwd(xc, tc)
        eta_t = torch.autograd.grad(eta.sum(), tc, create_graph=True)[0]
        eta_x = torch.autograd.grad(eta.sum(), xc, create_graph=True)[0]
        eta_xx = torch.autograd.grad(eta_x.sum(), xc, create_graph=True)[0]
        eta_xxx = torch.autograd.grad(eta_xx.sum(), xc, create_graph=True)[0]
        res = eta_t + c0t * eta_x + c1t * eta * eta_x + c2t * eta_xxx
        lp = (res ** 2).mean()

        # 边界 x=±20: eta=0
        xb = (torch.randint(0, 2, (args.bbc,), device=dev).float() * 40.0 - 20.0)
        tb = torch.rand(args.bbc, device=dev) * 4.0
        lb = (fwd(xb, tb) ** 2).mean()

        # 数据
        idx = torch.randint(0, Xd.numel(), (args.bdata,), device=dev)
        ld = ((fwd(Xd[idx], Td[idx]) - Ed[idx]) ** 2).mean()

        loss = args.w_pde * lp + args.w_bc * lb + args.w_data * ld
        loss.backward()
        opt.step()
        sched.step()

        if it % args.log_every == 0 or it == args.steps - 1:
            rv = float(r.detach()); rhov = float(rho.detach())
            er = abs(rv - R_TRUE) / R_TRUE
            erho = abs(rhov - RHO_TRUE) / RHO_TRUE
            hist.append((it, rv, rhov, float(loss), float(lp), float(lb), float(ld)))
            print(f"[{it:5d}] loss={loss.item():.2e} pde={lp.item():.2e} bc={lb.item():.1e} "
                  f"data={ld.item():.2e} | r={rv:.4f} (err {er*100:.2f}%) rho={rhov:.4f} (err {erho*100:.2f}%) "
                  f"{time.time()-t0:.0f}s")

    r = float(F.softplus(p_r)); rho = float(torch.sigmoid(p_rho))
    print(f"final: r={r:.4f} (true {R_TRUE}, rel {abs(r-R_TRUE)/R_TRUE*100:.2f}%)  "
          f"rho={rho:.4f} (true {RHO_TRUE}, rel {abs(rho-RHO_TRUE)/RHO_TRUE*100:.2f}%)")

    # 最终场
    with torch.no_grad():
        xg = torch.linspace(-20, 20, 256, device=dev)
        tg = torch.linspace(0, 4, 201, device=dev)
        XX, TT = torch.meshgrid(xg, tg, indexing="ij")
        pred = fwd(XX.ravel(), TT.ravel()).view(256, 201).cpu().numpy()
    ex, *_ = exact_solution(XX.cpu().numpy(), TT.cpu().numpy(), R_TRUE, RHO_TRUE)
    rel_field = np.linalg.norm(pred - ex) / np.linalg.norm(ex)

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", args.tag + ".npz")
    np.savez_compressed(out, hist=np.array(hist), r=r, rho=rho, pred=pred, exact=ex,
                        rel_field=rel_field, nx=args.nx, seed=args.seed)
    print(f"field relL2={rel_field:.4f}  saved {out}")


if __name__ == "__main__":
    main()