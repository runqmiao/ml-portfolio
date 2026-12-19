#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""57_eval_3d_cond.py — 把 56_pinn_3d_cond.py 训好的地形条件模型放到任意 3D FD 数据上算 relL2。

特征/条件与 56 完全一致（--cond 必须与训练时相同，默认 full）。
用法:
  python 57_eval_3d_cond.py --data fd3d_S5_e10_ny8_a15 --model pinn3d_cond_a05a30_s3000_model.pt \
      --tag evalcond_a05a30_on_a15
输出 results/<tag>.npz: pred, ids, rel, rel_sym, rel_asym, y_asym_frac
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def build_feats(d, ids, kx, ky, kz, cond):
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
    if cond in ("full", "local"):
        Hx = H3.mean(axis=1)
        anom = (H3 / Hx[:, None] - 1.0).astype(np.float32)
        feats += [hh.astype(np.float64), anom[iid, jjd].astype(np.float64)]
    if cond in ("full", "amp"):
        feats += [np.full(len(ids), float(d["amp"]), dtype=np.float64)]
    F = np.stack(feats, 1).astype(np.float32)
    return F, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--cond", default="full", choices=["full", "local", "amp", "none"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--kx", type=int, default=6)
    ap.add_argument("--ky", type=int, default=4)
    ap.add_argument("--kz", type=int, default=6)
    args = ap.parse_args()

    d = np.load(os.path.join(RES, args.data + ".npz"))
    ny = int(d["ny"]); NX, NZ = d["psi"].shape[0], d["psi"].shape[1]
    kbot3 = d["kbot3"]
    ids = []
    for i in range(1, NX):
        for j in range(ny):
            for k in range(kbot3[i, j] + 1):
                ids.append((i, k, j))
    ids = np.array(ids, dtype=np.int64)
    assert len(ids) == len(d["ids"]) and (ids == d["ids"]).all(), "ids 顺序不一致"
    F, mask = build_feats(d, ids, args.kx, args.ky, args.kz, args.cond)

    dev = torch.device("cpu")
    F_t = torch.tensor(F, device=dev); mask_t = torch.tensor(mask, device=dev)
    nin = F.shape[1]
    mods = [nn.Linear(nin, args.hidden), nn.Tanh()]
    for _ in range(args.layers - 1):
        mods += [nn.Linear(args.hidden, args.hidden), nn.Tanh()]
    mods += [nn.Linear(args.hidden, 2)]
    net = nn.Sequential(*mods).to(dev)
    mp = args.model if os.path.isabs(args.model) else os.path.join(RES, args.model)
    net.load_state_dict(torch.load(mp, map_location=dev))
    net.eval()
    with torch.no_grad():
        out = net(F_t)
    pred = ((mask_t * out[:, 0]).numpy() + 1j * (mask_t * out[:, 1]).numpy()).astype(np.complex128)

    iid, kkd, jjd = ids[:, 0], ids[:, 1], ids[:, 2]
    truth = d["psi"][iid, kkd, jjd]
    rel = float(np.linalg.norm(pred - truth) / np.linalg.norm(truth))

    psi = d["psi"]; p3 = np.zeros((NX, NZ, ny), dtype=np.complex128)
    p3[ids[:, 0], ids[:, 1], ids[:, 2]] = pred
    m3 = np.zeros((NX, NZ, ny), dtype=bool)
    for i in range(1, NX):
        for j in range(ny):
            m3[i, :kbot3[i, j] + 1, j] = True
    mean_y = psi.mean(axis=2); dev_t = psi - mean_y[:, :, None]
    ps = p3.mean(axis=2); ms = m3.mean(axis=2) > 0
    sym = float(np.linalg.norm((ps - mean_y)[ms]) / np.linalg.norm(mean_y[ms]))
    pdev = p3 - ps[:, :, None]
    asym = float(np.linalg.norm((pdev - dev_t)[m3]) / np.linalg.norm(dev_t[m3]))
    asym_frac = float(np.linalg.norm(dev_t[m3]) / np.linalg.norm(psi[m3]))

    print(f"data={args.data} model={args.model} cond={args.cond} n={len(ids)}")
    print(f"relL2={rel:.4f}  sym={sym:.4f}  asym={asym:.4f}  (truth y-asym frac {asym_frac:.4f})", flush=True)

    tag = args.tag or ("evalcond_" + os.path.basename(mp).replace("_model.pt", "") + "_on_" + args.data)
    np.savez_compressed(os.path.join(RES, tag + ".npz"), pred=pred.astype(np.complex64),
                        ids=ids, rel=rel, rel_sym=sym, rel_asym=asym, y_asym_frac=asym_frac)
    print("saved", tag)


if __name__ == "__main__":
    main()