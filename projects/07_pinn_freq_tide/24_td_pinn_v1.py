#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""24_td_pinn.py — 时域（初值问题）PINN：离散空间 + 3 点时间差分残差。

方程（与 22_td_fd.py 的离散一致）：
    ∂tt(Lψ) + σ ∂t(Lψ) + N² ψ_xx = 0,     L = ∂xx + ∂zz
未知点 i=1..NX−2 的湿点（x=L 那列 ψ=0，Dirichlet）；x=0 列 φ_k(t)=Re[φ_k e^{−iω't}]
作为 forcing 从 i=1 行进入（与 22 的 e(t) 完全同款）。
顶/底 ghost = −ψ_c；干点邻居 0。

网络 ψ_θ(x,z,t)；loss = mean(R²) + wic·mean(ψ(t=0)²)
可选 --causal：时间分 slab，按 Wang et al. 2022 的因果权重 w_m = exp(−ε Σ_{k<m} L_k)。

用法: python 24_td_pinn.py --steps 3000 --batch 256 --slabs 16 --causal 1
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
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--kx", type=int, default=6)
    ap.add_argument("--kz", type=int, default=6)
    ap.add_argument("--h", type=float, default=250.0)
    ap.add_argument("--batch", type=int, default=256)   # 每个 slab 的点数
    ap.add_argument("--slabs", type=int, default=16)
    ap.add_argument("--tend", type=float, default=16.0)  # 总时长（周期数）
    ap.add_argument("--causal", type=int, default=0)
    ap.add_argument("--ceps", type=float, default=10.0)
    ap.add_argument("--wic", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--tag", default="")
    ap.add_argument("--report", type=int, default=250)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = torch.device(args.device)

    tag_fd = f"fd_damped_{args.sec}_e{int(round(args.eps*100)):02d}"
    d = np.load(os.path.join(RES, tag_fd + ".npz"))
    xc, zc, wet, kbot = d["xc"], d["zc"], d["wet"], d["kbot"]
    n2, phi, om, H = d["n2"], d["phi"], float(d["om"]), d["H"]
    NX, NZ = wet.shape
    dx = float(xc[1] - xc[0]); dz = float(abs(zc[1] - zc[0]))
    L = float(xc[-1] - xc[0]); Hmax = float(H.max())
    omp = om * np.sqrt(1 - args.eps ** 2)
    sig = 2 * args.eps * om ** 2 / omp
    T = 2 * np.pi / omp
    Tend = args.tend * T
    h = args.h
    rz = (dx / dz) ** 2

    # ---- 未知点 i=1..NX-2 ----
    ii, kk = np.where(wet)
    keep = (ii >= 1) & (ii <= NX - 2)
    ii, kk = ii[keep], kk[keep]
    n = len(ii)
    ID = -np.ones((NX, NZ), dtype=np.int64)
    ID[ii, kk] = np.arange(n)

    li = -np.ones(n, np.int64); ri = -np.ones(n, np.int64)
    ui = -np.ones(n, np.int64); di = -np.ones(n, np.int64)
    bpr = np.zeros(n); bpi = np.zeros(n)
    for j in range(n):
        i, k = int(ii[j]), int(kk[j])
        if i == 1:
            if k <= kbot[0]:
                bpr[j] = phi[k].real; bpi[j] = phi[k].imag
        elif wet[i - 1, k]:
            li[j] = ID[i - 1, k]
        if i + 1 <= NX - 2 and wet[i + 1, k]:
            ri[j] = ID[i + 1, k]
        if k > 0:
            ui[j] = ID[i, k - 1]
        if k < kbot[i]:
            di[j] = ID[i, k + 1]
    gcount = (kk == 0).astype(np.float64) + (kk == kbot[ii]).astype(np.float64)

    # 与 22 的未知点顺序核对
    zt = np.load(os.path.join(RES, "td_fd_S5_e10_noramp.npz"))
    assert np.array_equal(zt["ii"], ii) and np.array_equal(zt["kk"], kk), "unknown order mismatch"
    truth_amp = zt["psi_t"].astype(np.complex128)     # 末周期复振幅（22 存的）

    X = torch.tensor((xc[ii] - xc[0]) / L, dtype=torch.float32, device=dev)
    Z = torch.tensor(zc[kk] / Hmax, dtype=torch.float32, device=dev)
    n2t = torch.tensor(n2[kk].astype(np.float32), device=dev)
    LI = torch.tensor(li, device=dev); RI = torch.tensor(ri, device=dev)
    UI = torch.tensor(ui, device=dev); DI = torch.tensor(di, device=dev)
    GCNT = torch.tensor(gcount.astype(np.float32), device=dev)
    BPR = torch.tensor(bpr.astype(np.float32), device=dev)
    BPI = torch.tensor(bpi.astype(np.float32), device=dev)

    nin = 4 + 2 * args.kx + 2 * args.kz + 4   # X,Z,tt,dec + fourier + cos/sin(θ,2θ)
    mods = [nn.Linear(nin, args.hidden), nn.Tanh()]
    for _ in range(args.layers - 1):
        mods += [nn.Linear(args.hidden, args.hidden), nn.Tanh()]
    mods += [nn.Linear(args.hidden, 1)]
    net = nn.Sequential(*mods).to(dev)

    def feats(Xq, Zq, t):
        th = omp * t
        tt = t / Tend
        dec = torch.exp(-0.5 * sig * t)
        fs = [Xq, Zq, tt, dec,
              torch.cos(th), torch.sin(th), torch.cos(2 * th), torch.sin(2 * th)]
        for k in range(1, args.kx + 1):
            fs += [torch.sin(2 * np.pi * k * Xq), torch.cos(2 * np.pi * k * Xq)]
        for k in range(1, args.kz + 1):
            fs += [torch.sin(2 * np.pi * k * Zq), torch.cos(2 * np.pi * k * Zq)]
        return torch.stack(fs, dim=-1)

    def psi_at(Xq, Zq, t):
        return net(feats(Xq, Zq, t)).squeeze(-1)

    def eval_AL_D(sel, tvec):
        """返回 (ALψ, Dxxψ) 在采样中心 sel、时刻 tvec 的值（已含 boundary forcing）。"""
        Xc, Zc = X[sel], Z[sel]
        pc = psi_at(Xc, Zc, tvec)
        sl, sr_, su, sd = LI[sel], RI[sel], UI[sel], DI[sel]

        def nb(s):
            m = (s >= 0).float()
            sc = s.clamp(min=0)
            return psi_at(X[sc], Z[sc], tvec) * m

        pl = nb(sl); pr = nb(sr_); pu = nb(su); pd = nb(sd)
        th = omp * tvec
        pl = pl + BPR[sel] * torch.cos(th) + BPI[sel] * torch.sin(th)
        al = (pl + pr - 2 * pc) + rz * (pu + pd - 2 * pc - GCNT[sel] * pc)
        dxx = pl + pr - 2 * pc
        return al, dxx

    def resid(sel, t):
        al_m, _ = eval_AL_D(sel, t - h)
        al_0, dxx0 = eval_AL_D(sel, t)
        al_p, _ = eval_AL_D(sel, t + h)
        R = (al_p - 2 * al_0 + al_m) / h ** 2 + sig * (al_p - al_m) / (2 * h) \
            + n2t[sel] * dxx0
        return R

    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    # ---- 归一化尺度：初始化时的残差 rms ----
    with torch.no_grad():
        sel = torch.randint(0, n, (max(args.batch * args.slabs, 1024),), device=dev)
        tv = torch.rand(sel.shape, device=dev) * (Tend - 2 * h) + h
        R0 = resid(sel, tv)
        scale = float((R0 ** 2).mean())
    print(f"scale0 = rms(R_init)^2 = {scale:.3e}", flush=True)

    def eval_relL2(K=24):
        with torch.no_grad():
            acc = torch.zeros(n, dtype=torch.complex64, device="cpu")
            idx_all = torch.arange(n, device=dev)
            for k in range(K):
                th = 2 * np.pi * k / K
                t = torch.full((n,), (args.tend - 1) * T + th / omp, device=dev)
                v = psi_at(X[idx_all], Z[idx_all], t).cpu().numpy().astype(np.float64)
                acc += torch.tensor(v * np.exp(1j * th), dtype=torch.complex64)
            amp = (2.0 / K) * acc.numpy().astype(np.complex128)
        rl = np.linalg.norm(amp - truth_amp) / np.linalg.norm(truth_amp)
        return float(rl), amp

    def sample_and_loss():
        if args.causal:
            edges = torch.linspace(h, Tend - h, args.slabs + 1, device=dev)
            ls = []
            for m in range(args.slabs):
                sel = torch.randint(0, n, (args.batch,), device=dev)
                tv = edges[m] + torch.rand(args.batch, device=dev) * (edges[m + 1] - edges[m])
                R = resid(sel, tv)
                ls.append((R ** 2).mean() / scale)
            ls = torch.stack(ls)
            w = torch.exp(-args.ceps * torch.cat([torch.zeros(1, device=dev), ls.detach().cumsum(0)[:-1]]))
            w = w / w.sum()
            lr_ = (w * ls).sum()
            return lr_, ls
        else:
            B = args.batch * args.slabs
            sel = torch.randint(0, n, (B,), device=dev)
            tv = torch.rand(B, device=dev) * (Tend - 2 * h) + h
            R = resid(sel, tv)
            return (R ** 2).mean() / scale, None

    t0 = time.time()
    for it in range(args.steps):
        opt.zero_grad()
        lres, ls = sample_and_loss()
        # IC: ψ(t=0)=0
        sel_ic = torch.randint(0, n, (1024,), device=dev)
        ic = (psi_at(X[sel_ic], Z[sel_ic], torch.zeros(1024, device=dev)) ** 2).mean()
        loss = lres + args.wic * ic
        loss.backward()
        opt.step(); sched.step()

        if it % args.report == 0 or it == args.steps - 1:
            rl, _ = eval_relL2()
            extra = ""
            if ls is not None:
                extra = " slabs=" + ",".join(f"{float(v):.1e}" for v in ls[:4]) + "..."
            print(f"[{it:5d}] loss={float(loss):.3e} res={float(lres):.3e} ic={float(ic):.2e} "
                  f"relL2={rl:.4f} {time.time()-t0:.0f}s{extra}", flush=True)

    rl, amp = eval_relL2()
    print(f"final relL2 = {rl:.4f}")
    tag = args.tag or f"td_pinn_{args.sec}_e{int(round(args.eps*100)):02d}"
    np.savez_compressed(os.path.join(RES, tag + ".npz"), amp=amp.astype(np.complex64),
                        ii=ii, kk=kk, rel=rl, eps=args.eps, sec=args.sec)
    torch.save(net.state_dict(), os.path.join(RES, tag + "_model.pt"))
    print("saved", tag)


if __name__ == "__main__":
    main()