#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""42_eval_cross_eps.py — 路线 B 跨 ε 泛化：用 ε=0.1 训练的 5 折 UNet 零样本测 ε=0.05 数据。

用法: python 42_eval_cross_eps.py --data b_dataset_e05.npz \
          --weights "pino_data_f{fold}_s1200_w12.pt" --out eval_cross_e10_to_e05.npz
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F

import importlib.util
_spec = importlib.util.spec_from_file_location("m36", os.path.join(os.path.dirname(os.path.abspath(__file__)), "36_pino_unet.py"))
m36 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(m36)

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
NX, NZ = 83, 200


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="b_dataset_e05.npz")
    ap.add_argument("--weights", default="pino_data_f{fold}_s1200_w12.pt")
    ap.add_argument("--width", type=int, default=12)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default="eval_cross_e10_to_e05.npz")
    args = ap.parse_args()
    dev = torch.device(args.device)
    d = np.load(os.path.join(RES, args.data))
    NS = len(d["secs"])
    fine = d["fine"].astype(np.complex128); coarse = d["coarse_interp"].astype(np.complex128)
    wet = d["wet"].astype(bool); H = d["H"]; xc = d["xc"]; zc = d["zc"]

    X = np.zeros((NS, 6, NX, NZ), dtype=np.float32)
    for i in range(NS):
        hh = (H[i] / H[i].max()).astype(np.float32)
        zz = (zc[i] / H[i].max()).astype(np.float32)
        xx = ((xc[i] - xc[i][0]) / (xc[i][-1] - xc[i][0])).astype(np.float32)
        X[i, 0] = coarse[i].real; X[i, 1] = coarse[i].imag
        X[i, 2] = wet[i]; X[i, 3] = hh[:, None]; X[i, 4] = zz[None, :]; X[i, 5] = xx[:, None]
    pad_b = 88 - NX
    Xt = F.pad(torch.tensor(X, device=dev), (0, 0, 0, pad_b))
    wet_t = torch.tensor(wet.astype(np.float32), device=dev)
    fre_t = torch.tensor(fine.real.astype(np.float32), device=dev)
    fim_t = torch.tensor(fine.imag.astype(np.float32), device=dev)
    cre_t = torch.tensor(coarse.real.astype(np.float32), device=dev)
    cim_t = torch.tensor(coarse.imag.astype(np.float32), device=dev)

    rel_pred = np.zeros(NS); rel_base = np.zeros(NS)
    for f in range(5):
        net = m36.UNet(6, 2, args.width).to(dev)
        net.load_state_dict(torch.load(os.path.join(RES, args.weights.format(fold=f)), map_location=dev))
        net.eval()
        with torch.no_grad():
            out = net(Xt)[:, :, :NX, :]
            a = (cre_t + out[:, 0]) * wet_t; b = (cim_t + out[:, 1]) * wet_t
        for i in range(NS):
            if i % 5 != f:
                continue
            den = torch.sqrt(((fre_t[i] ** 2 + fim_t[i] ** 2) * wet_t[i]).sum())
            rel_pred[i] = float(torch.sqrt(((a[i] - fre_t[i]) ** 2 + (b[i] - fim_t[i]) ** 2).mul(wet_t[i]).sum()) / den)
            rel_base[i] = float(torch.sqrt(((cre_t[i] - fre_t[i]) ** 2 + (cim_t[i] - fim_t[i]) ** 2).mul(wet_t[i]).sum()) / den)
    print("zero-shot cross-eps:")
    print("  coarse baseline mean %.4f median %.4f" % (rel_base.mean(), np.median(rel_base)))
    print("  UNet zero-shot   mean %.4f median %.4f" % (rel_pred.mean(), np.median(rel_pred)))
    print("  improved %d/%d" % (int((rel_pred < rel_base).sum()), NS))
    np.savez(os.path.join(RES, args.out), rel_pred=rel_pred, rel_base=rel_base)


if __name__ == "__main__":
    main()
