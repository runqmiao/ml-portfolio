#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""147_train_lstm.py —— 时空 LSTM：用历史帧 + 静态特征预测当前帧。

与 138 的静态 MLP 对比，看「时间信息」能否带来增益。

输入每个 (x,z) 位置：
  - 过去 K 帧的 |u|（K=8，间隔 1.5 h）
  - 静态特征：x/200、H/1000、z/H、坡度、logN2、CELT|u|
输出：当前帧的 |u|（按断面 P95 归一化）

用法：
    python 147_train_lstm.py --train v1 v3 v4 v5 --test r09 --epochs 60 --k 8
"""
import os, sys, argparse, time
import numpy as np
import torch
import torch.nn as nn
import importlib.util
HERE0 = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("m138", os.path.join(HERE0, "138_train_multisection.py"))
m138 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m138)

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
L = lambda v: os.path.join(PROJ, "data", "ml", "schism_2dv_%s.npz" % v)


def load(case, k=8, dz=3, skel="celt", hstep=1, extra=False):
    """返回 X(n_win, k, npos, nf_static), Y(n_win, k, npos)，按位置摊平。"""
    d = np.load(L(case))
    u = np.abs(d["u"]).astype("f4")            # (T, nx, nz)
    amp, x, H, dep_full = m138.schism_m2("schism_2dv_%s" % case)
    T, nx, nz = u.shape
    iz = np.arange(0, nz, dz)
    u = u[:, :, iz]
    nzs = len(iz)

    # 归一化尺度
    sc = float(np.percentile(u, 95))
    u = u / sc

    # 坡度
    kk = 5
    Hs = np.convolve(H, np.ones(2 * kk + 1) / (2 * kk + 1), mode="same")
    Hs[:kk] = H[:kk]; Hs[-kk:] = H[-kk:]
    slp = np.degrees(np.arctan(-np.gradient(Hs, x * 1000)))

    # 层结（用 r09 的 CELT 输入按深度插值）
    n2f = os.path.join(os.path.dirname(PROJ), "R_results", "R09_celtpy_results.npz")
    d2 = np.load(n2f)
    N2, zc = d2["N2_interpolated_values"], d2["z_out"]          # (nz_c, nx_c)
    zg = None
    zc_ = None
    dep = dep_full[:, iz]

    N2g = np.zeros((nx, nzs), "f4")
    for i in range(nx):
        j = int(np.clip(round(i / (nx - 1) * (N2.shape[1] - 1)), 0, N2.shape[1] - 1))
        N2g[i] = np.interp(dep[i], zc, N2[:, j])
    N2g = np.clip(N2g, 1e-8, None)

    # 线性骨架：celt = 解析解；dmd = 从该断面观测估的 M2 低频模态（脚本 163）
    if skel == "dmd":
        sf = os.path.join(PROJ, "data", "dmd_skel_%s.npz" % case)
        if not os.path.exists(sf):
            sf = os.path.join(PROJ, "data", "dmd_skel_r09.npz")
            print("  [提示] %s 无 DMD 骨架，回退 r09" % case)
        d4 = np.load(sf)
        cel = d4["amp"][:, iz].astype("f4")
    else:
        cf = os.path.join(PROJ, "data", "celt_py_%s.npz" % case)
        if not os.path.exists(cf):
            cf = os.path.join(PROJ, "data", "celt_py_r09.npz")
            print("  [提示] %s 无独立 CELT 解，回退 r09" % case)
        d3 = np.load(cf)
        uc = np.abs(d3["u"]); xu = d3["X_km"]; Hu = d3["H_profile"]; zu = d3["z_out"]
        if Hu[0] < Hu[-1]:
            xu = xu[-1] + xu[0] - xu; Hu = Hu[::-1]; uc = uc[:, ::-1]
        cel = np.full((nx, nzs), np.nan, "f4")
        for i in range(nx):
            jc = int(np.argmin(np.abs(Hu - H[i])))
            zv = zu <= Hu[jc]
            v = dep[i] <= H[i]
            cel[i, v] = np.interp(dep[i][v], zu[zv], uc[jc, zv])
        cel = np.nan_to_num(cel)
    cel = cel / max(sc, 1e-6)

    xc = np.repeat(x[:, None], nzs, 1)
    Hc = np.repeat(H[:, None], nzs, 1)
    zH = dep / H[:, None]
    Sc = np.repeat(slp[:, None], nzs, 1)
    feats = [xc / x.max(), Hc / 1000, zH, Sc, np.log10(N2g) + 6, cel]
    if extra:
        # 绝对深度（km）。z/H 是分层坐标，同一个 z/H 在 79 m 与 560 m 水深处
        # 对应完全不同的物理层级；补一维绝对深度让模型区分二者。
        feats.append(dep / 1000.0)
    static = np.stack(feats, -1)

    # 时间窗（H=1 时与旧行为完全一致；H>1 时每个窗口给出连续 H 帧目标）
    if hstep > T - k:
        hstep = max(1, T - k)
    nwin = T - k - hstep + 1
    Xs, Ys = [], []
    for t in range(nwin):
        Xs.append(u[t:t + k])                      # (k, nx, nzs)
        Ys.append(u[t + k:t + k + hstep])              # (H, nx, nzs)
    Xs = np.stack(Xs); Ys = np.stack(Ys)           # (nwin, k, nx, nzs) / (nwin, H, nx, nzs)
    nw, _, nx2, nz2 = Xs.shape
    Xs = Xs.transpose(0, 2, 3, 1).reshape(-1, k)[..., None]  # (N, k, 1)
    Ys = Ys.transpose(0, 2, 3, 1).reshape(-1, hstep)             # (N, H)
    nfc = static.shape[-1]
    st = np.repeat(static.reshape(1, -1, nfc), nw, 0).reshape(-1, nfc)
    stat = {"case": case, "scale": sc, "nwin": nw, "nx": nx, "nzs": nzs,
            "hstep": hstep, "nf": static.shape[-1],
            "x": x, "H": H, "dep": dep}
    return Xs, st, Ys, stat


class Net(nn.Module):
    def __init__(self, k, nf=6, hid=64):
        super().__init__()
        self.lstm = nn.LSTM(1, hid, num_layers=2, batch_first=True, dropout=0.1)
        self.fc = nn.Sequential(nn.Linear(hid + nf, 128), nn.SiLU(),
                                nn.Linear(128, 128), nn.SiLU(),
                                nn.Linear(128, 1))

    def forward(self, seq, st):
        o, _ = self.lstm(seq)
        return self.fc(torch.cat([o[:, -1], st], -1)).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=["v1", "v3", "v4", "v5"])
    ap.add_argument("--test", default="r09")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--dz", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop_celt", action="store_true", help="路线1：去掉 CELT 特征，纯几何")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(args.seed)

    print("加载训练断面 ...")
    Xtr, Str, Ytr = [], [], []
    for c in args.train:
        a, b, y, s = load(c, args.k, args.dz)
        print("  %s: 样本 %d  scale %.3f  nzs=%d" % (c, len(y), s["scale"], s["nzs"]))
        Xtr.append(a); Str.append(b); Ytr.append(y)
    Xtr = np.concatenate(Xtr); Str = np.concatenate(Str); Ytr = np.concatenate(Ytr)
    print("训练集 %s" % (Xtr.shape,))

    print("加载测试断面 ...")
    Xte, Ste, Yte, st = load(args.test, args.k, args.dz)
    print("  %s: 样本 %d" % (args.test, len(Yte)))

    if args.drop_celt:
        Xtr = Xtr[:, :, :]            # 时间序列不变
        Str = Str[:, :5]; Ste = Ste[:, :5]
        print("  已去掉 CELT 特征，静态维度 5")
    mu, sd = Str.mean(0), Str.std(0) + 1e-8
    Str = (Str - mu) / sd
    Ste = (Ste - mu) / sd

    net = Net(args.k, nf=Str.shape[1]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-6)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    n = len(Ytr)
    for ep in range(args.epochs):
        net.train()
        perm = np.random.permutation(n)
        tot = 0.0; cnt = 0
        t0 = time.time()
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            s = torch.tensor(Xtr[idx], dtype=torch.float32, device=dev)
            f = torch.tensor(Str[idx], dtype=torch.float32, device=dev)
            y = torch.tensor(Ytr[idx], dtype=torch.float32, device=dev)
            opt.zero_grad()
            loss = ((net(s, f) - y) ** 2).mean()
            loss.backward(); opt.step()
            tot += loss.item() * len(idx); cnt += len(idx)
        sch.step()
        print("  ep %3d  train %.6f  %.0fs" % (ep, tot / cnt, time.time() - t0), flush=True)

    net.eval()
    with torch.no_grad():
        p = []
        for i in range(0, len(Yte), args.batch):
            s = torch.tensor(Xte[i:i + args.batch], dtype=torch.float32, device=dev)
            f = torch.tensor(Ste[i:i + args.batch], dtype=torch.float32, device=dev)
            p.append(net(s, f).cpu().numpy())
    p = np.concatenate(p)

    r2 = 1 - ((p - Yte) ** 2).sum() / ((Yte - Yte.mean()) ** 2).sum()
    rn = np.median(np.abs(p - Yte) / np.maximum(np.abs(Yte), 1e-3))
    print("\n测试断面 %s：RMSE %.4f  R2 %.3f  |相对|中位 %.2f"
          % (args.test, np.sqrt(((p - Yte) ** 2).mean()), r2, rn))

    tag = args.tag or args.test
    np.savez(os.path.join(PROJ, "data", "ml", "lstm_%s.npz" % tag),
             y=Yte, pred=p, k=args.k, dz=args.dz,
             x=st["x"], H=st["H"], dep=st["dep"], nwin=st["nwin"], nx=st["nx"], nzs=st["nzs"])
    print("已写 data/ml/lstm_%s.npz" % tag)


if __name__ == "__main__":
    main()
