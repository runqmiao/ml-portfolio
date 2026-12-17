#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""13_diag_res.py — 对已保存的 PINN 模型做残差诊断（按列分布）。

用法: python 13_diag_res.py --tag pinn_damped_S5_e10_da64_wd10
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pinn_damped_S5_e10_da64_wd10")
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--sec", default="S5")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--kx", type=int, default=6)
    ap.add_argument("--kz", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=2048)
    args = ap.parse_args()

    dev = torch.device("cpu")
    d = np.load(os.path.join(RES, f"fd_damped_{args.sec}_e{int(round(args.eps*100)):02d}.npz"))
    xc, zc, H, wet, kbot = d["xc"], d["zc"], d["H"], d["wet"], d["kbot"]
    n2, phi, om = d["n2"], d["phi"], float(d["om"])
    k1out = complex(d["k1out"])
    truth_full = d["psi"]
    Hmax = float(H.max()); x0 = float(xc[0]); L = float(xc[-1] - xc[0])
    X1 = (xc - x0) / L; Zn = zc / Hmax
    omt = om * (1.0 + 1j * args.eps)
    coef = (1.0 - n2 / omt ** 2) * (Hmax / L) ** 2

    ii, kk = np.where(wet)
    keep = ii >= 1
    ii, kk = ii[keep], kk[keep]
    Xg = torch.tensor(X1[ii], dtype=torch.float32)
    Zg = torch.tensor(Zn[kk], dtype=torch.float32)
    hg = torch.tensor(H[ii] / Hmax, dtype=torch.float32)
    maskg = Zg * (Zg + hg)
    cr_g = torch.tensor(coef.real[kk], dtype=torch.float32)
    ci_g = torch.tensor(coef.imag[kk], dtype=torch.float32)
    truth = truth_full[ii, kk]

    nin = 2 + 2 * args.kx + 2 * args.kz
    mods = [nn.Linear(nin, args.hidden), nn.Tanh()]
    for _ in range(args.layers - 1):
        mods += [nn.Linear(args.hidden, args.hidden), nn.Tanh()]
    mods += [nn.Linear(args.hidden, 2)]
    net = nn.Sequential(*mods).to(dev)
    net.load_state_dict(torch.load(os.path.join(RES, args.tag + "_model.pt"), map_location=dev))
    net.eval()

    def fwd(X, Z):
        fs = [X, Z]
        for k in range(1, args.kx + 1):
            fs += [torch.sin(2 * np.pi * k * X), torch.cos(2 * np.pi * k * X)]
        for k in range(1, args.kz + 1):
            fs += [torch.sin(2 * np.pi * k * Z), torch.cos(2 * np.pi * k * Z)]
        out = net(torch.stack(fs, dim=-1))
        return out[..., 0], out[..., 1]

    with torch.no_grad():
        a, b = fwd(Xg, Zg)
        pv = (maskg * a).numpy() + 1j * (maskg * b).numpy()
    rl = np.linalg.norm(pv - truth) / np.linalg.norm(truth)
    print(f"tag={args.tag}  relL2={rl:.4f}")

    # 逐列 rms + 逐列残差
    n = Xg.numel()
    res2 = np.zeros(n)
    for s in range(0, n, args.chunk):
        sl = slice(s, min(s + args.chunk, n))
        Xc = Xg[sl].clone().requires_grad_(True)
        Zc = Zg[sl].clone().requires_grad_(True)
        aa, bb = fwd(Xc, Zc)
        mc = Zc * (Zc + hg[sl] + 0 * Xc)   # 列内 h 常数（同一列），无需插值
        U, V = mc * aa, mc * bb
        UX = torch.autograd.grad(U.sum(), Xc, create_graph=True, retain_graph=True)[0]
        VX = torch.autograd.grad(V.sum(), Xc, create_graph=True, retain_graph=True)[0]
        UZ = torch.autograd.grad(U.sum(), Zc, create_graph=True, retain_graph=True)[0]
        VZ = torch.autograd.grad(V.sum(), Zc, create_graph=True, retain_graph=True)[0]
        UXX = torch.autograd.grad(UX.sum(), Xc, create_graph=True, retain_graph=True)[0]
        VXX = torch.autograd.grad(VX.sum(), Xc, create_graph=False, retain_graph=True)[0]
        UZZ = torch.autograd.grad(UZ.sum(), Zc, create_graph=False, retain_graph=True)[0]
        VZZ = torch.autograd.grad(VZ.sum(), Zc, create_graph=False, retain_graph=True)[0]
        Rr = cr_g[sl] * UXX - ci_g[sl] * VXX + UZZ
        Ri = ci_g[sl] * UXX + cr_g[sl] * VXX + VZZ
        res2[sl] = (Rr ** 2 + Ri ** 2).detach().numpy()
    print(f"mean res^2 over wet = {res2.mean():.4g}  (rms {np.sqrt(res2.mean()):.3f})")

    cols = [5, 10, 20, 30, 40, 50, 60, 70, 75, 80, 82]
    print("col  Nwet  FD_rms  PINN_rms  res2_mean  |  FDmax  PINNmax")
    for c in cols:
        m = ii == c
        if m.sum() == 0:
            continue
        print(f"{c:3d} {m.sum():5d}  {np.sqrt(np.mean(abs(truth[m])**2)):.3f}   "
              f"{np.sqrt(np.mean(abs(pv[m])**2)):.3f}    {res2[m].mean():.3g}  |  "
              f"{abs(truth[m]).max():.3f}  {abs(pv[m]).max():.3f}")

    # 残差的列分布（粗分箱）
    print("\ncol-binned mean res2 (10 列一箱):")
    for c0 in range(0, 83, 10):
        m = (ii >= c0) & (ii < c0 + 10)
        if m.sum():
            print(f"  cols {c0:2d}-{c0+9:2d}: n={m.sum():5d}  res2={res2[m].mean():.3g}  "
                  f"FD_rms={np.sqrt(np.mean(abs(truth[m])**2)):.3f} "
                  f"PINN_rms={np.sqrt(np.mean(abs(pv[m])**2)):.3f}")


if __name__ == "__main__":
    main()