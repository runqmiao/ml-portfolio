#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""146_ablation.py —— 多断面训练的特征消融。

复用 138 的 build，逐个去掉特征，看 r09 留出测试的误差怎么变。
重点回答：CELT 到底贡献了多少？位置 x 是不是在偷看答案？

用法：
    python 146_ablation.py --epochs 2500
"""
import os, sys, argparse, json
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import importlib.util

spec = importlib.util.spec_from_file_location("m138", os.path.join(HERE, "138_train_multisection.py"))
m138 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m138)

FEATS = ["x(km)", "H/1000", "z/H", "坡度", "logN2", "CELT"]


def run(Xtr, Ytr, Xte, Yte, epochs, seed, dev):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(Xtr.shape[1], 128), nn.SiLU(),
        nn.Linear(128, 128), nn.SiLU(),
        nn.Linear(128, 128), nn.SiLU(),
        nn.Linear(128, 128), nn.SiLU(),
        nn.Linear(128, 1)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    xt = torch.tensor(Xtr, dtype=torch.float32, device=dev)
    yt = torch.tensor(Ytr, dtype=torch.float32, device=dev).view(-1, 1)
    for ep in range(epochs):
        opt.zero_grad()
        loss = ((net(xt) - yt) ** 2).mean()
        loss.backward(); opt.step(); sch.step()
        if ep % 500 == 0:
            print("    ep %4d  loss %.6f" % (ep, loss.item()), flush=True)
    with torch.no_grad():
        p = net(torch.tensor(Xte, dtype=torch.float32, device=dev)).cpu().numpy().ravel()
    return p


def score(y, p, c):
    r2 = 1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    rn = np.median(np.abs(p - y) / np.maximum(np.abs(y), 1e-3))
    rc = np.median(np.abs(c - y) / np.maximum(np.abs(y), 1e-3))
    return float(np.sqrt(((p - y) ** 2).mean())), float(r2), float(rn), float(rc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test", default="schism_2dv_r09")
    ap.add_argument("--train", nargs="+",
                    default=["schism_2dv_v1", "schism_2dv_v3", "schism_2dv_v4", "schism_2dv_v5"])
    args = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"

    print("构建数据 ...")
    Xtr, Ytr, _, _ = m138.build(args.train, 0, True)
    Xte, Yte, _, meta = m138.build([args.test], len(args.train), True)
    print("训练 %s  测试 %s" % (Xtr.shape, Yte.shape))
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xtr = (Xtr - mu) / sd
    Xte_raw = Xte.copy()
    Xte = (Xte - mu) / sd

    configs = [("all", []), ("no_slope", [3]), ("no_H", [1]), ("no_x", [0]),
               ("no_n2", [4]), ("no_celt", [5]), ("only_celt", [0, 1, 2, 3, 4]),
               ("celt+geom", [0, 1, 2, 3])]

    out = {}
    print("\n%-10s %-8s %-8s %-8s %-8s" % ("config", "RMSE", "R2", "rel_net", "rel_celt"))
    for name, drop in configs:
        keep = [i for i in range(Xtr.shape[1]) if i not in drop]
        p = run(Xtr[:, keep], Ytr, Xte[:, keep], Yte, args.epochs, args.seed, dev)
        r = score(Yte, p, Xte_raw[:, 5])
        out[name] = dict(rmse=r[0], r2=r[1], rel_net=r[2], rel_celt=r[3],
                         feats=[FEATS[i] for i in keep])
        print("%-10s %-8.4f %-8.3f %-8.2f %-8.2f" % (name, *r), flush=True)

    dst = os.path.join(PROJ, "results", "ablation_loo.json")
    json.dump(out, open(dst, "w"), ensure_ascii=False, indent=2)
    print("\n已写", dst)


if __name__ == "__main__":
    main()
