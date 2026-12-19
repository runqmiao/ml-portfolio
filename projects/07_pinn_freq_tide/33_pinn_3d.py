#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""33_pinn_3d.py — 三维频域内潮预条件残差 PINN（x, y, z）。

和 21_pinn_precond.py 同一套写法（P = ILU 近似逆，loss = ‖P(Aψ−b)‖²），
只是未知点为三维网格 (i,k,j)，7 点算子；输入加 y 坐标与 y 向 Fourier 特征。
数据: results/fd3d_{sec}_e{pp}_ny{NY}_a{AMP}.npz（32_fd_3d.py 生成）。
"""
import argparse
import os
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def build_operator_3d(d):
    kbot3, n2 = d["kbot3"], d["n2"]
    om, eps = float(d["om"]), float(d["eps"])
    phi, k1out = d["phi"], complex(d["k1out"])
    dx, dz = float(d["dx"]), float(d["dz"])
    ny = int(d["ny"]); NX, NZ = kbot3.shape[0], d["psi"].shape[1]
    omt = om * (1.0 + 1j * eps)
    cx = (omt ** 2 - n2) / dx ** 2
    cz = omt ** 2 / dz ** 2

    idx = -np.ones((NX, NZ, ny), dtype=np.int64)
    ids = []
    for i in range(1, NX):
        for j in range(ny):
            for k in range(kbot3[i, j] + 1):
                idx[i, k, j] = len(ids)
                ids.append((i, k, j))
    n = len(ids)
    rows, cols, vals = [], [], []
    rhs = np.zeros(n, dtype=complex)

    def add(r, c, v):
        rows.append(r); cols.append(c); vals.append(v)

    for r, (i, k, j) in enumerate(ids):
        if i < NX - 1:
            add(r, r, -2.0 * cx[k] - 2.0 * cz)
        else:
            add(r, r, cx[k] * (-1.0 + 1j * k1out * dx) - 2.0 * cz)
        add(r, r, -2.0 * cx[k])  # y 对角
        if i - 1 == 0:
            rhs[r] -= cx[k] * phi[k]
        elif k <= kbot3[i - 1, j]:
            add(r, idx[i - 1, k, j], cx[k])
        if i + 1 < NX and k <= kbot3[i + 1, j]:
            add(r, idx[i + 1, k, j], cx[k])
        for dj in (-1, 1):
            j2 = (j + dj) % ny
            if k <= kbot3[i, j2]:
                add(r, idx[i, k, j2], cx[k])
        if k == 0:
            add(r, r, -cz)
        else:
            add(r, idx[i, k - 1, j], cz)
        if k == kbot3[i, j]:
            add(r, r, -cz)
        else:
            add(r, idx[i, k + 1, j], cz)

    A = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    return A, rhs, np.array(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="fd3d_S5_e10_ny8_a15")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--kx", type=int, default=6)
    ap.add_argument("--ky", type=int, default=4)
    ap.add_argument("--kz", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--precond", default="ilu", choices=["none", "ilu", "exact"])
    ap.add_argument("--iludrop", type=float, default=1e-3)
    ap.add_argument("--ilufill", type=float, default=50.0)
    ap.add_argument("--masknorm", type=int, default=1)
    ap.add_argument("--order", default="orig", choices=["orig", "kij"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--init", default="", help="warm start: 已有 _model.pt（results/ 下文件名或绝对路径）")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device)

    d = np.load(os.path.join(RES, args.file + ".npz"))
    ny = int(d["ny"]); NX = d["psi"].shape[0]
    xc, zc, H3, n2 = d["xc"], d["zc"], d["H3"], d["n2"]
    Hmax = float(H3.max()); x0 = float(xc[0]); L = float(xc[-1] - xc[0])
    X1 = (xc - x0) / L; Zn = zc / Hmax

    A, rhs, ids = build_operator_3d(d)
    n = len(ids)
    iid, kkd, jjd = ids[:, 0], ids[:, 1], ids[:, 2]
    p = None
    if args.order == "kij":
        assert args.precond == "ilu"
        p = np.lexsort((jjd, iid, kkd))   # 层优先排序：k 最外、j 最内
    X = X1[iid]; Z = Zn[kkd]; Y = jjd.astype(np.float64) / ny
    hh = (H3[iid, jjd] / Hmax).astype(np.float32)
    mask = (Z * (Z + hh)).astype(np.float32)
    if args.masknorm:
        mask = mask / (hh * hh / 4.0 + 1e-12)

    feats = [X, Y, Z]
    for k in range(1, args.kx + 1):
        feats += [np.sin(2 * np.pi * k * X), np.cos(2 * np.pi * k * X)]
    for k in range(1, args.ky + 1):
        feats += [np.sin(2 * np.pi * k * Y), np.cos(2 * np.pi * k * Y)]
    for k in range(1, args.kz + 1):
        feats += [np.sin(2 * np.pi * k * Z), np.cos(2 * np.pi * k * Z)]
    F = torch.tensor(np.stack(feats, 1).astype(np.float32), device=dev)
    mask_t = torch.tensor(mask, device=dev)
    nin = F.shape[1]
    print(f"file={args.file} n={n} nin={nin}", flush=True)

    mods = [nn.Linear(nin, args.hidden), nn.Tanh()]
    for _ in range(args.layers - 1):
        mods += [nn.Linear(args.hidden, args.hidden), nn.Tanh()]
    mods += [nn.Linear(args.hidden, 2)]
    net = nn.Sequential(*mods).to(dev)
    if args.init:
        mp = args.init if os.path.isabs(args.init) else os.path.join(RES, args.init)
        net.load_state_dict(torch.load(mp, map_location=dev))
        print("init from", args.init, flush=True)

    AH = A.conj().T.tocsr()
    if args.precond == "none":
        P = lambda r: r
        PH = lambda q: q
    elif args.precond == "ilu":
        t0 = time.time()
        if p is None:
            Ap, AHp = A, AH
            P = lambda r: ilu.solve(r)
        else:
            Ap = A[p][:, p].tocsr(); AHp = Ap.conj().T.tocsr()
        ilu = spl.spilu(Ap.tocsc(), drop_tol=args.iludrop, fill_factor=args.ilufill,
                        permc_spec=("NATURAL" if p is not None else "COLAMD"))
        PH_ilu = spl.spilu(AHp.tocsc(), drop_tol=args.iludrop, fill_factor=args.ilufill,
                           permc_spec=("NATURAL" if p is not None else "COLAMD"))
        print(f"spilu x2 {time.time()-t0:.0f}s nnz={ilu.nnz}", flush=True)
        if p is None:
            P = lambda r: ilu.solve(r)
        else:
            P = lambda r: ilu.solve(r)
        PH = lambda q: PH_ilu.solve(q)
    else:
        t0 = time.time()
        lu = spl.splu(A.tocsc())
        print(f"splu {time.time()-t0:.0f}s nnz={lu.nnz}", flush=True)
        P = lambda r: lu.solve(r)
        PH = lambda q: lu.solve(q, trans="H")

    truth = d["psi"][iid, kkd, jjd]
    print("truth residual",
          np.linalg.norm(A @ truth - rhs) / np.linalg.norm(rhs), flush=True)

    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    t0 = time.time()
    for it in range(args.steps):
        out = net(F)
        a = mask_t * out[:, 0]; b = mask_t * out[:, 1]
        psi_np = (a.detach().cpu().numpy() + 1j * b.detach().cpu().numpy()).astype(np.complex128)
        if p is None:
            r = A @ psi_np - rhs
            q = P(r)
            w = AH @ PH(q)
        else:
            r = (A @ psi_np - rhs)[p]
            q = P(r)
            w_p = AHp @ PH(q)
            w = np.empty_like(w_p); w[p] = w_p
        Lval = float(np.mean(np.abs(q) ** 2))
        if it == 0:
            scale = 1.0 / max(Lval, 1e-300)
        wr_t = torch.tensor(w.real.astype(np.float32), device=dev)
        wi_t = torch.tensor(w.imag.astype(np.float32), device=dev)
        loss_s = 2.0 * scale * (wr_t * a + wi_t * b).sum() / n
        opt.zero_grad(); loss_s.backward(); opt.step(); sched.step()

        if it % 500 == 0 or it == args.steps - 1:
            rl = float(np.linalg.norm(psi_np - truth) / np.linalg.norm(truth))
            print(f"[{it:5d}] L={Lval:.3e} relL2={rl:.4f} {time.time()-t0:.0f}s", flush=True)

    out = net(F)
    psi_np = ((mask_t * out[:, 0]).detach().cpu().numpy()
              + 1j * (mask_t * out[:, 1]).detach().cpu().numpy()).astype(np.complex128)
    rl = float(np.linalg.norm(psi_np - truth) / np.linalg.norm(truth))
    print(f"final relL2 = {rl:.4f}")
    tag = args.tag or f"pinn3d_{args.precond}_{args.file}_masknorm{args.masknorm}"
    np.savez_compressed(os.path.join(RES, tag + ".npz"), pred=psi_np.astype(np.complex64),
                        ids=ids, rel=rl)
    torch.save(net.state_dict(), os.path.join(RES, tag + "_model.pt"))
    print("saved", tag)


if __name__ == "__main__":
    main()