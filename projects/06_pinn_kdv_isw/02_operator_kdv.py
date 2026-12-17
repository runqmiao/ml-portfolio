#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""02_operator_kdv.py — 复现 arXiv:2506.14236 Sec.III.1 的 KdV 解算子学习。

学 G: (rho, h1, a) -> eta(X)（随波坐标下的稳态孤立波，论文 Eq.4-5）。
训练集：在论文给定范围 rho∈[0.9,1], h1∈[4,10] (h2=1), a∈[-0.4,-0.05] 均匀采样 nsets 组，
每组在 X∈[-40,40] 取 3000 点算解析解；测试集用论文 Table 1 的 5 组参数。
用法: python 02_operator_kdv.py --nsets 100 --steps 20000 --device mps
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn

G = 9.81
H2 = 1.0

TEST_SETS = [(0.932, 4.794, -0.366), (0.918, 4.120, -0.082), (0.983, 4.132, -0.106),
             (0.986, 7.956, -0.102), (0.940, 7.764, -0.256)]
# 论文 Table 1 的 MAE（10 / 100 / 1000 组）
PAPER_MAE = np.array([
    [2.195e-2, 1.548e-3, 4.425e-4],
    [1.950e-2, 1.377e-3, 5.873e-4],
    [1.792e-2, 1.734e-3, 7.517e-4],
    [1.574e-2, 1.237e-3, 5.256e-4],
    [7.831e-2, 6.574e-3, 4.900e-4]])


def eta_exact(X, rho, h1, a):
    c0 = np.sqrt(G * h1 * H2 * (1.0 - rho) / (H2 + rho * h1))
    c1 = -1.5 * c0 * (rho * h1 ** 2 - H2 ** 2) / (rho * H2 * h1 ** 2 + h1 * H2 ** 2)
    c2 = c0 / 6.0 * (rho * H2 ** 2 * h1 + h1 ** 2 * H2) / (rho * h1 + H2)
    lam = np.sqrt(12.0 * c2 / (a * c1))
    return a / np.cosh(X / lam) ** 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nsets", type=int, default=100)
    ap.add_argument("--nx", type=int, default=3000)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--tag", default="op_100")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)

    X = np.linspace(-40.0, 40.0, args.nx)
    rho = rng.uniform(0.9, 1.0, args.nsets)
    h1 = rng.uniform(4.0, 10.0, args.nsets)
    a = rng.uniform(-0.4, -0.05, args.nsets)

    Xt = np.broadcast_to(X[None, :], (args.nsets, args.nx)).ravel()
    Rt = np.repeat(rho, args.nx); Ht = np.repeat(h1, args.nx); At = np.repeat(a, args.nx)
    Et = eta_exact(Xt, Rt, Ht, At)

    def norm(rt, ht, at, xt):
        return np.stack([(rt - 0.95) / 0.05, (ht - 7.0) / 3.0, (at + 0.225) / 0.175, xt / 40.0], 1)

    Ftr = torch.tensor(norm(Rt, Ht, At, Xt), dtype=torch.float32, device=dev)
    Ytr = torch.tensor(Et, dtype=torch.float32, device=dev)

    mods = [nn.Linear(4, args.hidden), nn.Tanh()]
    for _ in range(args.layers - 1):
        mods += [nn.Linear(args.hidden, args.hidden), nn.Tanh()]
    mods += [nn.Linear(args.hidden, 1)]
    net = nn.Sequential(*mods).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-5)

    t0 = time.time()
    n = Ftr.shape[0]
    for it in range(args.steps):
        opt.zero_grad()
        idx = torch.randint(0, n, (args.batch,), device=dev)
        pred = net(Ftr[idx]).squeeze(-1)
        loss = ((pred - Ytr[idx]) ** 2).mean()
        loss.backward(); opt.step(); sched.step()
        if it % 2000 == 0 or it == args.steps - 1:
            print(f"[{it:5d}] mse={loss.item():.3e} {time.time()-t0:.0f}s")

    # 测试 5 组参数
    mae = []
    with torch.no_grad():
        for (rr, hh, aa) in TEST_SETS:
            Xg = np.linspace(-40, 40, args.nx)
            Fte = torch.tensor(norm(np.full_like(Xg, rr), np.full_like(Xg, hh),
                                    np.full_like(Xg, aa), Xg), dtype=torch.float32, device=dev)
            p = net(Fte).squeeze(-1).cpu().numpy()
            e = eta_exact(Xg, rr, hh, aa)
            mae.append(np.mean(np.abs(p - e)))
    mae = np.array(mae)
    print("test MAE (ours) :", " ".join(f"{v:.3e}" for v in mae))
    print("test MAE (paper):", " ".join(f"{PAPER_MAE[i, [10, 100, 1000].index(args.nsets) if args.nsets in (10, 100, 1000) else 1]:.3e}" for i in range(5)))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", args.tag + ".npz")
    np.savez_compressed(out, mae=mae, nsets=args.nsets, seed=args.seed)
    print("saved", out)


if __name__ == "__main__":
    main()