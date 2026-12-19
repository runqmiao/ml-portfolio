#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""59_cond_feature_probe.py — 条件化 3D 模型到底用了哪些输入特征？（推理期特征替换探针）

做法：拿 56 训好的 full 模型（features = 35 维 Fourier + hh + anom + amp），
在 a15 数据上不动网络，只改输入特征里的条件通道，看 relL2 怎么变：
  orig     原样特征（= 57 的评测，应为 0.0757）
  amp->x   把 amp 标量通道改成 x（局部 hh/anom 仍是 a15 的真值）
  no_anom  把 anom 通道清零（保留 hh 与 amp）
  flat     hh 换成 H(x)/Hmax 的水平均值（去掉 y 方向 P 的地形起伏），anom=0，amp 保留
  no_cond  hh=0, anom=0, amp=0（相当于只给 35 维 Fourier）
用法:
  python 59_cond_feature_probe.py --data fd3d_S5_e10_ny8_a15 --model pinn3d_cond_a05a30_sum_s3000_model.pt
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def build_feats_full(d, ids, kx=6, ky=4, kz=6):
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
    Hx = H3.mean(axis=1)
    anom = (H3 / Hx[:, None] - 1.0).astype(np.float32)
    feats += [hh.astype(np.float64), anom[iid, jjd].astype(np.float64),
              np.full(len(ids), float(d["amp"]), dtype=np.float64)]
    F = np.stack(feats, 1).astype(np.float32)
    return F, mask, hh, anom[iid, jjd], float(d["amp"]), (Hx / Hmax)[iid], Z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="fd3d_S5_e10_ny8_a15")
    ap.add_argument("--model", default="pinn3d_cond_a05a30_sum_s3000_model.pt")
    ap.add_argument("--tag", default="probe_cond_a05a30sum_on_a15")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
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
    assert len(ids) == len(d["ids"]) and (ids == d["ids"]).all()

    F0, mask, hh, anom, amp, hx_n, Z = build_feats_full(d, ids)
    truth = d["psi"][ids[:, 0], ids[:, 1], ids[:, 2]]

    mods = [nn.Linear(F0.shape[1], args.hidden), nn.Tanh()]
    for _ in range(args.layers - 1):
        mods += [nn.Linear(args.hidden, args.hidden), nn.Tanh()]
    mods += [nn.Linear(args.hidden, 2)]
    net = nn.Sequential(*mods)
    net.load_state_dict(torch.load(os.path.join(RES, args.model), map_location="cpu"))
    net.eval()

    ihh, ianom, iamp = 35, 36, 37
    cases = [("orig", F0),
             (f"amp->0.05", None), (f"amp->0.30", None), ("amp->0.175", None),
             ("no_anom", None), ("flat", None), ("no_cond", None)]
    mask_t = torch.tensor(mask)
    res = {}
    for name, _ in cases:
        F = F0.copy()
        if name.startswith("amp->"):
            F[:, iamp] = float(name.split("->")[1])
        elif name == "no_anom":
            F[:, ianom] = 0.0
        elif name == "flat":
            F[:, ihh] = hx_n.astype(np.float32)
            F[:, ianom] = 0.0
        elif name == "no_cond":
            F[:, ihh] = 0.0; F[:, ianom] = 0.0; F[:, iamp] = 0.0
        with torch.no_grad():
            out = net(torch.tensor(F))
        pred = (mask_t * out[:, 0]).numpy() + 1j * (mask_t * out[:, 1]).numpy()
        rel = float(np.linalg.norm(pred - truth) / np.linalg.norm(truth))
        res[name] = rel
        print(f"  {name:>12s}  relL2={rel:.4f}", flush=True)

    print(f"data={args.data} model={args.model} amp_true={amp}")
    np.savez_compressed(os.path.join(RES, args.tag + ".npz"),
                        names=np.array(list(res.keys())), rel=np.array(list(res.values())),
                        data=args.data, model=args.model, amp_true=amp)
    print("saved", args.tag)


if __name__ == "__main__":
    main()