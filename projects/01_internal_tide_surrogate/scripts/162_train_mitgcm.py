#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""162_train_mitgcm.py —— 17 条 MITgcm 断面的 M2 振幅场学习（可解释 ML 第一步）。

不依赖 CELT：直接学 "什么静态条件下，|u| 会在大/在哪里大"。
 输入特征：x/L、H/1000、z/H、坡度、log10(N2)、近底临界性 gamma
 输出标签：|u|_M2 / 该断面 P95（逐断面归一化，保证跨断面可比）
 验证：留一断面（LOSO），另给"气候态基线"（训练集平均场）作对照

用法：
  python 162_train_mitgcm.py --test T1 --epochs 1500      # 单折
  python 162_train_mitgcm.py --loo                        # 全 17 折
"""
import os, sys, glob, argparse, json
import numpy as np
import torch
import torch.nn as nn
from scipy.linalg import eigh

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
OM = 2 * np.pi / 44712.0
ML = os.path.join(PROJ, "data", "ml")


def load_sec(sec, dz=2):
    d = np.load(os.path.join(ML, "mitgcm_%s.npz" % sec))
    u, t = d["u"].astype("f8"), d["t"]
    H, x_km, zz = d["H"], d["x_km"], d["z"][0]
    sel = t >= 0.3
    tt = t[sel] * 86400.0
    uu = u[sel] - u[sel].mean(axis=1, keepdims=True)
    amp = np.abs((uu * np.exp(-1j * OM * tt)[:, None, None]).sum(0) * 2.0 / sel.sum())
    wet = zz >= -H[:, None]

    # 层结（与 161 一致）
    T = np.fromfile(os.path.join(os.path.dirname(PROJ), "mitgcm-slope", "sec_" + sec, "T.init"),
                    dtype=">f8").reshape(200, 83)
    bathy = -H
    dzm = (H.max() + 20.0) / 200
    icol = int(np.argmax(H))
    N2 = np.zeros(200)
    N2[1:-1] = 9.81e-3 * (T[:-2, icol] - T[2:, icol]) / (2 * dzm)
    N2[0], N2[-1] = N2[1], N2[-2]
    N2 = np.maximum(N2, 1e-8)
    z_mit = dzm * (np.arange(200) + 0.5)
    N2f = np.tile(np.interp(-zz[:, 0], z_mit, N2)[:, None], (1, 200))

    # 地形量与近底临界性
    k = 5
    Hs = np.convolve(H, np.ones(2 * k + 1) / (2 * k + 1), mode="same")
    Hs[:k], Hs[-k:] = H[:k], H[-k:]
    slp = np.degrees(np.arctan(-np.gradient(Hs, x_km * 1000)))
    tanc = np.sqrt(OM ** 2 / np.maximum(N2[-1] - OM ** 2, 1e-12))
    g = np.abs(np.gradient(Hs, x_km * 1000)) / tanc

    L = x_km[-1] - x_km[0]
    iz = np.arange(0, 200, dz)
    X = np.stack([
        np.repeat(((x_km - x_km[0]) / L)[:, None], len(iz), 1),
        np.repeat((H / 1000)[:, None], len(iz), 1),
        (-zz[:, iz]) / H[:, None],
        np.repeat((slp / 45.0)[:, None], len(iz), 1),
        np.log10(N2f[:, iz]) + 6,
        np.repeat(np.clip(np.log10(np.maximum(g, 1e-3)), -2, 1)[:, None], len(iz), 1),
    ], -1)
    Y = amp[:, iz]
    W = wet[:, iz]
    p95 = np.percentile(Y[W], 95)
    return X[W], (Y[W] / p95), p95, x_km, H, (-zz[:, iz]) / H[:, None], W, Y, iz


class MLP(nn.Module):
    def __init__(self, nin, w=192, d=5):
        super().__init__()
        Ls, last = [], nin
        for _ in range(d):
            Ls += [nn.Linear(last, w), nn.SiLU()]
            last = w
        Ls += [nn.Linear(last, 1)]
        self.net = nn.Sequential(*Ls)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train(Xtr, Ytr, ep, seed=0, dev="cpu"):
    torch.manual_seed(seed)
    net = MLP(Xtr.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=ep)
    a = torch.tensor(Xtr, dtype=torch.float32, device=dev)
    b = torch.tensor(Ytr, dtype=torch.float32, device=dev)
    for e in range(ep):
        net.train(); opt.zero_grad()
        loss = (net(a) - b).pow(2).mean()
        loss.backward(); opt.step(); sch.step()
    net.eval()
    return net


def r2(y, p):
    return 1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="T1")
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--loo", action="store_true")
    ap.add_argument("--out", default="mitgcm_loso.json")
    args = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"

    secs = sorted(os.path.basename(p)[7:-4] for p in glob.glob(os.path.join(ML, "mitgcm_*.npz")))
    cache = {}
    for s in secs:
        X, Y, p95, xk, H, zH, W, Yf, iz = load_sec(s)
        cache[s] = dict(X=X, Y=Y, p95=p95)
    print("载入 %d 条断面，样本量 %s" % (len(secs), [len(cache[s]["X"]) for s in secs][:4]))

    tests = secs if args.loo else [args.test]
    res = []
    for ts in tests:
        trs = [s for s in secs if s != ts]
        Xtr = np.concatenate([cache[s]["X"] for s in trs])
        Ytr = np.concatenate([cache[s]["Y"] for s in trs])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
        net = train((Xtr - mu) / sd, Ytr, args.epochs, dev=dev)
        with torch.no_grad():
            p = net(torch.tensor((cache[ts]["X"] - mu) / sd, dtype=torch.float32, device=dev)).cpu().numpy()
        y = cache[ts]["Y"]
        # 气候态基线：训练集分箱平均（用 x 归一化位置 + z/H 两维）
        base = np.full_like(y, Ytr.mean())
        r = dict(sec=ts, n=len(y), r2_net=r2(y, p), r2_base=r2(y, base),
                 rmse_net=float(np.sqrt(((p - y) ** 2).mean())),
                 rmse_base=float(np.sqrt(((base - y) ** 2).mean())))
        res.append(r)
        print("  %-10s R2 网络 %.3f  基线 %.3f   RMSE %.4f / %.4f" %
              (ts, r["r2_net"], r["r2_base"], r["rmse_net"], r["rmse_base"]))

    m = lambda k: float(np.mean([r[k] for r in res]))
    print("\n均值  R2 网络 %.3f   基线 %.3f   RMSE %.4f / %.4f"
          % (m("r2_net"), m("r2_base"), m("rmse_net"), m("rmse_base")))
    json.dump(res, open(os.path.join(PROJ, "results", args.out), "w"), indent=1)


if __name__ == "__main__":
    main()