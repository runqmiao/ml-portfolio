#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""27_gen_pinn_precond.py — 「正压潮生成」模型的预条件残差 PINN（对应文献：operator preconditioning for PINMs）。

loss 不再是 ‖Aψ + b‖²，而是 ‖P(Aψ + b)‖²，P 是 A 的某种近似逆：
  --precond none  普通离散残差（= 18 的写法，但这里全批量）；
  --precond jac   P = diag(A)^{-1}（对角缩放）;
  --precond ilu   P = ILU(A)^{-1}（scipy.sparse.linalg.spilu）;
  --precond exact P = A^{-1}（splu，退化成监督 loss）。

由于 loss 对 ψ 是二次型，逐点梯度：
  ∇θ L = 2 Re⟨ A^H P^H P r , ∂ψ/∂θ ⟩ / n,  r = Aψ + b
所以每步在 numpy 里算 w = A^H P^H P r，然后让 torch 的
  loss_s = 2 Re Σ conj(w) ψ / n
做反传（它的梯度与 L 完全一致），实际 L 另在 numpy 里算出来打印。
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


def build_operator(d):
    """生成模型的算子：z=0 给 Ψ=Q；z=−H 给 0；x=0 辐射 −i k1；x=L 辐射 +i k1out。"""
    wet, kbot, n2, om, eps = d["wet"], d["kbot"], d["n2"], float(d["om"]), float(d["eps"])
    xc, zc = d["xc"], d["zc"]
    k1 = complex(d["k1"]); k1out = complex(d["k1out"]); Q = float(d["Q"])
    omt = om * (1.0 + 1j * eps)
    dx = float(xc[1] - xc[0]); dz = float(abs(zc[1] - zc[0]))
    cx = (omt ** 2 - n2) / dx ** 2
    cz = omt ** 2 / dz ** 2
    NX, NZ = wet.shape
    idx = -np.ones((NX, NZ), dtype=np.int64)
    ids = []
    for i in range(0, NX):
        for k in range(kbot[i] + 1):
            idx[i, k] = len(ids); ids.append((i, k))
    n = len(ids)
    rows, cols, vals = [], [], []
    rhs = np.zeros(n, dtype=complex)

    def add(r, c, v):
        rows.append(r); cols.append(c); vals.append(v)

    for r, (i, k) in enumerate(ids):
        if i == 0:
            add(r, r, cx[k] * (-1.0 + 1j * k1 * dx) - 2.0 * cz)
            if wet[1, k]:
                add(r, idx[1, k], cx[k])
        elif i == NX - 1:
            add(r, r, cx[k] * (-1.0 + 1j * k1out * dx) - 2.0 * cz)
            if wet[i - 1, k]:
                add(r, idx[i - 1, k], cx[k])
        else:
            add(r, r, -2.0 * cx[k] - 2.0 * cz)
            for ii in (i - 1, i + 1):
                if wet[ii, k]:
                    add(r, idx[ii, k], cx[k])
        if k == 0:
            add(r, r, -cz)
            rhs[r] -= 2.0 * Q * cz
        else:
            add(r, idx[i, k - 1], cz)
        if k == kbot[i]:
            add(r, r, -cz)
        else:
            add(r, idx[i, k + 1], cz)
    A = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    return A, rhs, np.array(ids), idx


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
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--precond", default="ilu", choices=["none", "jac", "ilu", "exact"])
    ap.add_argument("--iludrop", type=float, default=1e-4)
    ap.add_argument("--ilufill", type=float, default=50.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--genfile", default="fd_gen_S5_e10.npz")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device)

    d = np.load(os.path.join(RES, args.genfile))
    wet, kbot, H = d["wet"], d["kbot"], d["H"]
    xc, zc = d["xc"], d["zc"]
    Hmax = float(H.max()); x0 = float(xc[0]); L = float(xc[-1] - xc[0])
    X1 = (xc - x0) / L; Zn = zc / Hmax

    A, rhs, ids, _ = build_operator(d)
    n = len(ids)
    ii, kk = ids[:, 0], ids[:, 1]
    X = X1[ii]; Z = Zn[kk]
    mask = np.ones(len(ids), dtype=np.float32)   # 生成模型：BC 已在算子行里，不hard-mask

    feats = [X, Z]
    for k in range(1, args.kx + 1):
        feats += [np.sin(2 * np.pi * k * X), np.cos(2 * np.pi * k * X)]
    for k in range(1, args.kz + 1):
        feats += [np.sin(2 * np.pi * k * Z), np.cos(2 * np.pi * k * Z)]
    F = torch.tensor(np.stack(feats, 1).astype(np.float32), device=dev)
    mask_t = torch.tensor(mask, device=dev)
    nin = F.shape[1]

    mods = [nn.Linear(nin, args.hidden), nn.Tanh()]
    for _ in range(args.layers - 1):
        mods += [nn.Linear(args.hidden, args.hidden), nn.Tanh()]
    mods += [nn.Linear(args.hidden, 2)]
    net = nn.Sequential(*mods).to(dev)

    # ---- 预条件 ----
    AH = A.conj().T.tocsr()
    if args.precond == "none":
        P = lambda r: r
        PH = lambda q: q
    elif args.precond == "jac":
        dg = A.diagonal()
        P = lambda r: r / dg
        PH = lambda q: q / np.conj(dg)
    elif args.precond == "ilu":
        ilu = spl.spilu(A.tocsc(), drop_tol=args.iludrop, fill_factor=args.ilufill)
        PH_ilu = spl.spilu(AH.tocsc(), drop_tol=args.iludrop, fill_factor=args.ilufill)
        P = lambda r: ilu.solve(r)
        PH = lambda q: PH_ilu.solve(q)
    else:  # exact
        lu = spl.splu(A.tocsc())
        P = lambda r: lu.solve(r)
        PH = lambda q: lu.solve(q, trans="H")

    truth = d["psi"] if d["psi"].ndim == 1 else d["psi"][ii, kk]

    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    t0 = time.time()
    for it in range(args.steps):
        out = net(F)
        a = mask_t * out[:, 0]; b = mask_t * out[:, 1]
        psi_np = (a.detach().cpu().numpy() + 1j * b.detach().cpu().numpy()).astype(np.complex128)
        r = A @ psi_np - rhs
        q = P(r)
        w = AH @ PH(q)                      # = A^H P^H P r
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
    tag = args.tag or f"pinn_gen_pre_{args.precond}_{args.sec}_e{int(round(args.eps*100)):02d}"
    np.savez_compressed(os.path.join(RES, tag + ".npz"), pred=psi_np.astype(np.complex64),
                        ii=ii, kk=kk, rel=rl, eps=args.eps, sec=args.sec)
    torch.save(net.state_dict(), os.path.join(RES, tag + "_model.pt"))
    print("saved", tag)


if __name__ == "__main__":
    main()