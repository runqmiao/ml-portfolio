#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""04_pinn_envelope.py — 相位因子化（WKB 包络）复振幅 PINN。

把解写成  psi = exp(i*theta(X)) * w(X,Z),  w = mask * (u + i v),
theta'(X) = L * k1(x)，k1(x) 是每一列局地 Sturm-Liouville 的模态 1 波数。
代入原方程后残差：
  Re: coef*(U_XX - 2 th' V_X - th'^2 U - th'' V) + U_ZZ
  Im: coef*(V_XX + 2 th' U_X - th'^2 V + th'' U) + V_ZZ
边界：X=0  w = phi1 (u=phi1, v=0)；
      X=1  w_X = i (c_rad - th'(1)) w   （c_rad = k1out*L）
--flat 时改用平板 + 常 N^2 的解析解做 sanity check。

用法: python 04_pinn_envelope.py --steps 4000 --batch 4096 --device mps --tag pinn_env_s7
      python 04_pinn_envelope.py --flat --steps 1500 --device mps --tag pinn_env_flat
"""
import argparse
import os
import time

import numpy as np
import scipy.linalg as sla
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
NX, NZ = 83, 200


def local_k1(n2, om, dz, kb):
    """第 i 列的局地模态 1 波数（同 01b 的离散方式）。"""
    nk = kb + 1
    main = -2.0 / dz ** 2 * np.ones(nk)
    main[0] = main[-1] = -3.0 / dz ** 2
    off = 1.0 / dz ** 2 * np.ones(nk - 1)
    D2 = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
    B = (n2[:nk] - om ** 2) / om ** 2
    lam = sla.eigh(-D2, np.diag(B), eigvals_only=True)
    return float(np.sqrt(np.min(lam[lam > 0])))


def build_data(flat: bool, n2flat: float = 4e-4):
    d = np.load(os.path.join(RES, "fd_rad_S7.npz"))
    om, dx, dz = float(d["om"]), float(d["dx"]), float(d["dz"])
    H = d["H"]; xc = d["xc"]; zc = d["zc"]
    Hmax = float(H.max()); x0 = float(xc[0]); L = float(xc[-1] - xc[0])
    X = (xc - x0) / L
    om2 = om ** 2

    if flat:
        H = np.full(NX, Hmax)
        wet = np.ones((NX, NZ), dtype=bool)
        kbot = np.full(NX, NZ - 1, dtype=int)
        n2 = np.full(NZ, n2flat)
        phi = np.sin(np.pi * (zc / Hmax + 1.0))
        k1 = np.full(NX, np.pi / (Hmax * np.sqrt(n2flat / om2 - 1.0)))
        k1out = float(k1[-1])
    else:
        wet, kbot = d["wet"], d["kbot"]
        n2, phi, k1out = d["n2"], d["phi"], float(d["k1out"])
        k1 = np.array([local_k1(n2, om, dz, int(kb)) for kb in kbot])

    thp = k1 * L
    th = np.concatenate([[0.0], np.cumsum(0.5 * (thp[1:] + thp[:-1]) * np.diff(X))])
    thpp = np.gradient(thp, X)
    c_eff = k1out * L - thp[-1]
    return dict(om=om, dx=dx, dz=dz, H=H, xc=xc, zc=zc, Hmax=Hmax, L=L, X=X,
                wet=wet, kbot=kbot, n2=n2, phi=phi, k1=k1, th=th, thp=thp,
                thpp=thpp, c_eff=c_eff, om2=om2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--kx", type=int, default=6)
    ap.add_argument("--kz", type=int, default=6)
    ap.add_argument("--wb", type=float, default=100.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--flat", action="store_true")
    ap.add_argument("--tag", default="pinn_env_run")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = torch.device(args.device)
    B = build_data(args.flat)
    xc, zc, H, wet, kbot = B["xc"], B["zc"], B["H"], B["wet"], B["kbot"]
    n2, phi, om2 = B["n2"], B["phi"], B["om2"]
    Hmax, L = B["Hmax"], B["L"]

    ii, kk = np.where(wet)
    keep = ii >= 1
    ii, kk = ii[keep], kk[keep]
    Xg = torch.tensor(B["X"][ii], dtype=torch.float32, device=dev)
    Zg = torch.tensor(zc[kk] / Hmax, dtype=torch.float32, device=dev)
    n2g = torch.tensor(n2[kk], dtype=torch.float32, device=dev)
    coef = (1.0 - n2g / om2) * (Hmax / L) ** 2
    hg = torch.tensor(H[ii] / Hmax, dtype=torch.float32, device=dev)
    maskg = Zg * (Zg + hg)
    thg = torch.tensor(B["th"][ii], dtype=torch.float32, device=dev)
    thpg = torch.tensor(B["thp"][ii], dtype=torch.float32, device=dev)
    thppg = torch.tensor(B["thpp"][ii], dtype=torch.float32, device=dev)

    kb0 = int(kbot[0]); kbn = int(kbot[-1])
    Xb0 = torch.zeros(kb0 + 1, dtype=torch.float32, device=dev)
    Zb0 = torch.tensor(zc[:kb0 + 1] / Hmax, dtype=torch.float32, device=dev)
    maskb0 = (Zb0.detach() * (Zb0.detach() + float(H[0]) / Hmax))
    phib = torch.tensor(phi[:kb0 + 1], dtype=torch.float32, device=dev)

    Xb1 = torch.ones(kbn + 1, dtype=torch.float32, device=dev).requires_grad_(True)
    Zb1 = torch.tensor(zc[:kbn + 1] / Hmax, dtype=torch.float32, device=dev).requires_grad_(True)
    zb1n = (zc[:kbn + 1] / Hmax).astype(np.float32)
    maskb1 = torch.tensor(zb1n * (zb1n + float(H[-1]) / Hmax), dtype=torch.float32, device=dev)
    c_eff = float(B["c_eff"])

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
    truth_flat = d_truth = None
    if args.flat:
        Xn = torch.tensor(B["X"], dtype=torch.float32, device=dev)
        Zn = torch.tensor(zc / Hmax, dtype=torch.float32, device=dev)
        XX, ZZ = torch.meshgrid(Xn, Zn, indexing="ij")
        c = float(B["thp"][0])
        truth_full = (torch.sin(np.pi * (ZZ + 1.0)) * torch.exp(1j * c * XX)).cpu().numpy()
        truth_flat = truth_full[ii, kk]
    else:
        truth_flat = np.load(os.path.join(RES, "fd_rad_S7.npz"))["psi"]
        truth_flat = truth_flat[ii, kk]

    t0 = time.time()
    for it in range(args.steps):
        opt.zero_grad()
        sel = torch.randint(0, Xg.numel(), (args.batch,), device=dev)
        Xc = Xg[sel].clone().requires_grad_(True)
        Zc = Zg[sel].clone().requires_grad_(True)
        a, b = fwd(Xc, Zc)
        mc = maskg[sel]
        U, V = mc * a, mc * b
        UX = torch.autograd.grad(U.sum(), Xc, create_graph=True, retain_graph=True)[0]
        VX = torch.autograd.grad(V.sum(), Xc, create_graph=True, retain_graph=True)[0]
        UZ = torch.autograd.grad(U.sum(), Zc, create_graph=True, retain_graph=True)[0]
        VZ = torch.autograd.grad(V.sum(), Zc, create_graph=True, retain_graph=True)[0]
        UXX = torch.autograd.grad(UX.sum(), Xc, create_graph=True, retain_graph=True)[0]
        VXX = torch.autograd.grad(VX.sum(), Xc, create_graph=True, retain_graph=True)[0]
        UZZ = torch.autograd.grad(UZ.sum(), Zc, create_graph=True, retain_graph=True)[0]
        VZZ = torch.autograd.grad(VZ.sum(), Zc, create_graph=True, retain_graph=True)[0]
        cf = coef[sel]; tp = thpg[sel]; tpp = thppg[sel]
        Rr = cf * (UXX - 2 * tp * VX - tp ** 2 * U - tpp * V) + UZZ
        Ri = cf * (VXX + 2 * tp * UX - tp ** 2 * V + tpp * U) + VZZ
        lp = (Rr ** 2 + Ri ** 2).mean()

        a0, b0 = fwd(Xb0, Zb0)
        l0 = ((maskb0 * a0 - phib) ** 2).mean() + ((maskb0 * b0) ** 2).mean()

        a1, b1 = fwd(Xb1, Zb1)
        U1, V1 = maskb1 * a1, maskb1 * b1
        U1X = torch.autograd.grad(U1.sum(), Xb1, create_graph=True, retain_graph=True)[0]
        V1X = torch.autograd.grad(V1.sum(), Xb1, create_graph=True, retain_graph=True)[0]
        l1 = ((U1X + c_eff * V1) ** 2 + (V1X - c_eff * U1) ** 2).mean()

        loss = lp + args.wb * (l0 + l1)
        loss.backward(); opt.step(); sched.step()

        if it % 500 == 0 or it == args.steps - 1:
            with torch.no_grad():
                aa, bb = fwd(Xg, Zg)
                wv = (maskg * aa).cpu().numpy() + 1j * (maskg * bb).cpu().numpy()
                pv = wv * np.exp(1j * B["th"][ii])
            rl = np.linalg.norm(pv - truth_flat) / np.linalg.norm(truth_flat)
            print(f"[{it:5d}] loss={loss.item():.3e} pde={lp.item():.3e} l0={l0.item():.1e} l1={l1.item():.1e} "
                  f"relL2={rl:.4f} {time.time()-t0:.0f}s")

    with torch.no_grad():
        aa, bb = fwd(Xg, Zg)
        wv = (maskg * aa).cpu().numpy() + 1j * (maskg * bb).cpu().numpy()
        pv = wv * np.exp(1j * B["th"][ii])
    rl = np.linalg.norm(pv - truth_flat) / np.linalg.norm(truth_flat)
    print(f"final rel L2 = {rl:.4f}")
    np.savez_compressed(os.path.join(RES, args.tag + ".npz"), pred=pv, ii=ii, kk=kk, rel=rl,
                        flat=args.flat, th=B["th"], k1=B["k1"])
    print("saved", args.tag)


if __name__ == "__main__":
    main()