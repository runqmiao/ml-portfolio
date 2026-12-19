#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""53_pinn_3d_mix.py — 3D PINN 多地形混合训练（一个网络，多个 amp 数据集的预条件残差求和）。

和 33_pinn_3d.py 同一个网络/同一套写法，只是每步对所有 amp 数据集各算一遍：
  r_k = A_k ψθ(F_k) − rhs_k,  q_k = ILU_k⁻¹ r_k,  w_k = A_kᴴ ILU_k⁻ᴴ q_k
  两种更新：--mode alt（默认）每步只用一个 amp（轮转，等价于平均损失的 SGD）；--mode sum 一次
反向所有 amp 相加（实测 lr=1e-3 下 1000 步内发散到 relL2~80，保留作对照）。
loss_k = 2·scale_k·Re⟨w_k, ψθ⟩ / n_k，scale_k = 1/L0_k（各自第一步归一）。用来检验：混合多个地形（如 a05+a30）训出的模型能不能零样本落到没见过
的地形（a15 / a30）上。

用法:
  python 53_pinn_3d_mix.py --files fd3d_S5_e10_ny8_a05,fd3d_S5_e10_ny8_a30 --steps 3000 \
      --iludrop 5e-4 --ilufill 50 --tag pinn3d_mix_a05a30_s3000
输出 results/<tag>.npz: rels (n_amp,), rel（均值）, pred_{k}, ids_{k}；模型 <tag>_model.pt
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
        add(r, r, -2.0 * cx[k])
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


def feats_for(d, ids, kx, ky, kz):
    ny = int(d["ny"]); xc, zc, H3 = d["xc"], d["zc"], d["H3"]
    Hmax = float(H3.max()); x0 = float(xc[0]); L = float(xc[-1] - xc[0])
    X1 = (xc - x0) / L; Zn = zc / Hmax
    iid, kkd, jjd = ids[:, 0], ids[:, 1], ids[:, 2]
    X = X1[iid]; Z = Zn[kkd]; Y = jjd.astype(np.float64) / ny
    hh = (H3[iid, jjd] / Hmax).astype(np.float32)
    mask = (Z * (Z + hh)).astype(np.float32)
    mask = mask / (hh * hh / 4.0 + 1e-12)
    feats = [X, Y, Z]
    for k in range(1, kx + 1):
        feats += [np.sin(2 * np.pi * k * X), np.cos(2 * np.pi * k * X)]
    for k in range(1, ky + 1):
        feats += [np.sin(2 * np.pi * k * Y), np.cos(2 * np.pi * k * Y)]
    for k in range(1, kz + 1):
        feats += [np.sin(2 * np.pi * k * Z), np.cos(2 * np.pi * k * Z)]
    F = np.stack(feats, 1).astype(np.float32)
    truth = d["psi"][iid, kkd, jjd]
    return F, mask, truth


def load_amp(name, args, dev):
    d = np.load(os.path.join(RES, name + ".npz"))
    A, rhs, ids = build_operator_3d(d)
    F, mask, truth = feats_for(d, ids, args.kx, args.ky, args.kz)
    n = len(ids)
    t0 = time.time()
    AH = A.conj().T.tocsr()
    ilu = spl.spilu(A.tocsc(), drop_tol=args.iludrop, fill_factor=args.ilufill, permc_spec="COLAMD")
    PH_ilu = spl.spilu(AH.tocsc(), drop_tol=args.iludrop, fill_factor=args.ilufill, permc_spec="COLAMD")
    print(f"  {name}: n={n} nnz={ilu.nnz} spilu {time.time()-t0:.1f}s", flush=True)
    amp = dict(name=name, A=A, AH=AH, rhs=rhs, ids=ids, n=n,
               F=torch.tensor(F, device=dev), mask=torch.tensor(mask, device=dev), truth=truth,
               ilu=ilu, PH_ilu=PH_ilu, H3=d["H3"], xc=d["xc"], zc=d["zc"], ny=int(d["ny"]))
    amp["res0"] = float(np.linalg.norm(A @ truth - rhs) / np.linalg.norm(rhs))
    return amp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", required=True, help="逗号分隔的数据集名（results/ 下不带 .npz）")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--kx", type=int, default=6)
    ap.add_argument("--ky", type=int, default=4)
    ap.add_argument("--kz", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--iludrop", type=float, default=1e-3)
    ap.add_argument("--ilufill", type=float, default=50.0)
    ap.add_argument("--init", default="")
    ap.add_argument("--mode", default="alt", choices=["alt", "sum"])
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device)

    names = [s.strip() for s in args.files.split(",") if s.strip()]
    amps = [load_amp(nm, args, dev) for nm in names]
    nin = amps[0]["F"].shape[1]

    mods = [nn.Linear(nin, args.hidden), nn.Tanh()]
    for _ in range(args.layers - 1):
        mods += [nn.Linear(args.hidden, args.hidden), nn.Tanh()]
    mods += [nn.Linear(args.hidden, 2)]
    net = nn.Sequential(*mods).to(dev)
    if args.init:
        mp = args.init if os.path.isabs(args.init) else os.path.join(RES, args.init)
        net.load_state_dict(torch.load(mp, map_location=dev))
        print("init from", args.init, flush=True)

    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    scales = [None] * len(amps)
    t0 = time.time()

    def forward_np(amp, out):
        a = amp["mask"] * out[:, 0]; b = amp["mask"] * out[:, 1]
        psi = (a.detach().cpu().numpy() + 1j * b.detach().cpu().numpy()).astype(np.complex128)
        return a, b, psi

    def task_loss(k, out=None):
        amp = amps[k]
        if out is None:
            out = net(amp["F"])
        a, b, psi = forward_np(amp, out)
        r = amp["A"] @ psi - amp["rhs"]
        q = amp["ilu"].solve(r)
        w = amp["AH"] @ amp["PH_ilu"].solve(q)
        Lval = float(np.mean(np.abs(q) ** 2))
        if scales[k] is None:
            scales[k] = 1.0 / max(Lval, 1e-300)
        wr_t = torch.tensor(w.real.astype(np.float32), device=dev)
        wi_t = torch.tensor(w.imag.astype(np.float32), device=dev)
        loss = 2.0 * scales[k] * (wr_t * a + wi_t * b).sum() / amp["n"]
        return loss, psi

    for it in range(args.steps):
        if args.mode == "alt":
            k = it % len(amps)
            loss, _ = task_loss(k)
        else:
            loss = 0.0
            ps = []
            for k in range(len(amps)):
                lk, psi = task_loss(k)
                loss = loss + lk; ps.append(psi)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()

        if it % 500 == 0 or it == args.steps - 1:
            with torch.no_grad():
                rels, Ls = [], []
                for amp in amps:
                    out = net(amp["F"])
                    a, b, psi = forward_np(amp, out)
                    rels.append(float(np.linalg.norm(psi - amp["truth"]) / np.linalg.norm(amp["truth"])))
                    q = amp["ilu"].solve(amp["A"] @ psi - amp["rhs"])
                    Ls.append(float(np.mean(np.abs(q) ** 2)))
            rs = " ".join(f"{x:.4f}" for x in rels)
            ls = " ".join(f"{x:.2e}" for x in Ls)
            print(f"[{it:5d}] relL2: [{rs}] mean={np.mean(rels):.4f} L: [{ls}] {time.time()-t0:.0f}s", flush=True)

    # final
    preds, rels = [], []
    with torch.no_grad():
        for amp in amps:
            out = net(amp["F"])
            _, _, psi = forward_np(amp, out)
            preds.append(psi)
            rels.append(float(np.linalg.norm(psi - amp["truth"]) / np.linalg.norm(amp["truth"])))
    print("final rels", " ".join(f"{r:.4f}" for r in rels), "mean", f"{np.mean(rels):.4f}", flush=True)

    tag = args.tag or ("pinn3d_mix_" + "_".join(n.split("_")[-1] for n in names) + f"_s{args.steps}")
    out = dict(rels=np.array(rels), rel=np.mean(rels))
    for k, (amp, psi) in enumerate(zip(amps, preds)):
        out[f"pred_{k}"] = psi.astype(np.complex64)
        out[f"ids_{k}"] = amp["ids"]
    np.savez_compressed(os.path.join(RES, tag + ".npz"), **out)
    torch.save(net.state_dict(), os.path.join(RES, tag + "_model.pt"))
    print("saved", tag)


if __name__ == "__main__":
    main()