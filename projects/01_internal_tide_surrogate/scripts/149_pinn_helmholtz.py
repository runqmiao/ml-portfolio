#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""149_pinn_helmholtz.py —— 路线3：把内波垂向结构方程作为物理约束。

线性内波的垂向结构满足亥姆霍兹方程：
    d²u/dz² + k²(N² - ω²)/ω² · u = 0

网络预测 û(t,x,z)，加两项损失：
  L = MSE(û, u) + λ_phys · mean( R² ) + λ_smooth · mean( |d²û/dz²|² )
其中 R 是方程残差，k 取 CELT 第一斜压模态的波数（只在深于 300 m 处使用，
浅端 k 退化不可用）。

按 (时间窗, x) 组织成完整垂向剖面，才能算 d²/dz²。

用法：
    python 149_pinn_helmholtz.py --epochs 150 --lam 0.02
"""
import os, sys, argparse, time
import numpy as np
import torch
import torch.nn as nn
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
_spec = importlib.util.spec_from_file_location("m138", os.path.join(HERE, "138_train_multisection.py"))
m138 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m138)

OM = 1.405189028e-04
G = 9.81


def load(case, k=8, dz=3):
    """返回序列 X(N,k)、静态 st(N,6)、标签 Y(N)、以及网格索引。"""
    d = np.load(os.path.join(PROJ, "data", "ml", "schism_2dv_%s.npz" % case))
    u = np.abs(d["u"]).astype("f4")
    amp, x, H, dep_full = m138.schism_m2("schism_2dv_%s" % case)
    T, nx, nz = u.shape
    iz = np.arange(0, nz, dz)
    nzs = len(iz)
    u = u[:, :, iz]
    dep = dep_full[:, iz]
    sc = float(np.percentile(u, 95))
    u = u / sc

    kk = 5
    Hs = np.convolve(H, np.ones(2 * kk + 1) / (2 * kk + 1), mode="same")
    Hs[:kk] = H[:kk]; Hs[-kk:] = H[-kk:]
    slp = np.degrees(np.arctan(-np.gradient(Hs, x * 1000)))

    n2f = os.path.join(os.path.dirname(PROJ), "R_results", "R09_celtpy_results.npz")
    d2 = np.load(n2f)
    N2, zc = d2["N2_interpolated_values"], d2["z_out"]
    N2g = np.zeros((nx, nzs), "f4")
    for i in range(nx):
        j = int(np.clip(round(i / (nx - 1) * (N2.shape[1] - 1)), 0, N2.shape[1] - 1))
        N2g[i] = np.interp(dep[i], zc, N2[:, j])
    N2g = np.clip(N2g, 1e-8, None)

    d3 = np.load(os.path.join(PROJ, "data", "celt_py_r09.npz"))
    uc = np.abs(d3["u"]); xu = d3["X_km"]; Hu = d3["H_profile"]; zu = d3["z_out"]
    celt_k = d3["k"]
    if Hu[0] < Hu[-1]:
        xu = xu[-1] + xu[0] - xu; Hu = Hu[::-1]; uc = uc[:, ::-1]; celt_k = celt_k[:, ::-1]
    cel = np.full((nx, nzs), np.nan, "f4")
    kfield = np.zeros(nx, "f4")
    for i in range(nx):
        jc = int(np.argmin(np.abs(Hu - H[i])))
        zv = zu <= Hu[jc]
        v = dep[i] <= H[i]
        cel[i, v] = np.interp(dep[i][v], zu[zv], uc[jc, zv])
        kk2 = abs(celt_k[jc, 1]) if (celt_k.ndim == 2 and celt_k.shape[1] > 1) else abs(celt_k[jc])
        kfield[i] = kk2
    cel = np.nan_to_num(cel) / max(sc, 1e-6)

    xc = np.repeat(x[:, None], nzs, 1)
    Hc = np.repeat(H[:, None], nzs, 1)
    zH = dep / H[:, None]
    Sc = np.repeat(slp[:, None], nzs, 1)
    static = np.stack([xc / x.max(), Hc / 1000, zH, Sc, np.log10(N2g) + 6, cel], -1)

    nwin = T - k
    Xs = np.stack([u[t:t + k] for t in range(nwin)])   # (nwin,k,nx,nzs)
    Ys = np.stack([u[t + k] for t in range(nwin)])     # (nwin,nx,nzs)
    return (Xs.astype("f4"), static.astype("f4"), Ys.astype("f4"),
            dict(case=case, scale=sc, nx=nx, nzs=nzs, x=x, H=H, dep=dep,
                 N2=N2g, k=kfield, nwin=nwin))


class Net(nn.Module):
    def __init__(self, k=8, nf=6, hid=64):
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
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--dz", type=int, default=3)
    ap.add_argument("--lam", type=float, default=0.02, help="物理残差权重")
    ap.add_argument("--lam_s", type=float, default=1e-3, help="垂向平滑权重")
    ap.add_argument("--batch_x", type=int, default=64, help="每批抽多少个 (win,x) 剖面")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(args.seed)

    print("加载训练断面 ...")
    data = []
    for c in args.train:
        Xs, st, Ys, meta = load(c, args.k, args.dz)
        print("  %s: nwin=%d nx=%d nzs=%d scale %.3f" % (c, meta["nwin"], meta["nx"], meta["nzs"], meta["scale"]))
        data.append((Xs, st, Ys, meta))
    Xte, Ste0, Yte0, mte = load(args.test, args.k, args.dz)
    print("  %s: nwin=%d (测试)" % (args.test, mte["nwin"]))

    # 静态特征标准化（所有训练断面合并）
    allst = np.concatenate([d[1].reshape(-1, d[1].shape[-1]) for d in data])
    mu, sd = allst.mean(0), allst.std(0) + 1e-8

    net = Net(args.k, nf=allst.shape[1]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-6)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    for ep in range(args.epochs):
        net.train()
        tot = phys = sm = 0.0; nb = 0
        t0 = time.time()
        for Xs, st, Ys, meta in data:
            nwin, nx, nzs = meta["nwin"], meta["nx"], meta["nzs"]
            # 随机抽 (win, x) 剖面
            wi = np.random.randint(0, nwin, args.batch_x)
            xi = np.random.randint(0, nx, args.batch_x)
            seq = Xs[wi, :, xi, :].reshape(args.batch_x, args.k, nzs)   # (B,k,nzs)
            seq = seq.transpose(0, 2, 1)                                # (B,nzs,k)
            fs = st[xi][:, :, :]                                        # (B,nzs,6)
            fs = (fs - mu) / sd
            yt = Ys[wi, xi, :]                                          # (B,nzs)
            # 用一个 LSTM 前向吃 (B*nzs, k, 1)
            seq_t = torch.tensor(seq.reshape(-1, args.k, 1), dtype=torch.float32, device=dev)
            fs_t = torch.tensor(fs.reshape(-1, fs.shape[-1]), dtype=torch.float32, device=dev)
            yt_t = torch.tensor(yt.reshape(-1), dtype=torch.float32, device=dev)
            pred = net(seq_t, fs_t).view(args.batch_x, nzs)

            mse = ((pred - yt_t.view(args.batch_x, nzs)) ** 2).mean()

            # 物理：垂向二阶差分 + k²(N²-ω²)/ω² u
            Hh = torch.tensor(meta["H"][xi], dtype=torch.float32, device=dev).view(-1, 1)
            N2b = torch.tensor(meta["N2"][xi], dtype=torch.float32, device=dev)
            kb = torch.tensor(meta["k"][xi], dtype=torch.float32, device=dev).view(-1, 1)
            dzv = (Hh / (nzs - 1)).view(-1, 1)
            d2 = (pred[:, 2:] - 2 * pred[:, 1:-1] + pred[:, :-2]) / dzv ** 2
            coef = (kb[:, :] ** 2) * (N2b[:, 1:-1] - OM ** 2) / OM ** 2
            # 只在深于 300 m 且 |coef| 合理的点约束
            msk = (torch.abs(coef) < 50) & torch.isfinite(coef) & (Hh > 300)
            resid = d2 + coef * pred[:, 1:-1]
            pr = (resid ** 2 * msk).sum() / msk.sum().clamp(min=1)
            smth = (d2 ** 2).mean()

            loss = mse + args.lam * pr + args.lam_s * smth
            opt.zero_grad(); loss.backward(); opt.step()
            tot += mse.item(); phys += pr.item(); sm += smth.item(); nb += 1
        sch.step()
        print("  ep %3d  mse %.5f  phys %.3e  smooth %.3e  %.0fs"
              % (ep, tot / nb, phys / nb, sm / nb, time.time() - t0), flush=True)

    # 测试
    net.eval()
    nwin, nx, nzs = mte["nwin"], mte["nx"], mte["nzs"]
    preds = np.zeros((nwin, nx, nzs), "f4")
    with torch.no_grad():
        for i in range(0, nx, 32):
            j = min(i + 32, nx)
            seq = Xte[:, :, i:j, :].reshape(nwin, args.k, j - i, nzs).transpose(0, 2, 3, 1)
            fs = (Ste0[i:j, :, :] - mu) / sd
            fs = np.broadcast_to(fs[None], (nwin, j - i, nzs, fs.shape[-1]))
            seq_t = torch.tensor(seq.reshape(-1, args.k, 1), dtype=torch.float32, device=dev)
            fs_t = torch.tensor(fs.reshape(-1, fs.shape[-1]), dtype=torch.float32, device=dev)
            preds[:, i:j] = net(seq_t, fs_t).cpu().numpy().reshape(nwin, j - i, nzs)

    p = preds.ravel(); y = Yte0.ravel()
    r2 = 1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print("\nPINN 测试断面 %s：RMSE %.4f  R2 %.3f  |相对|中位 %.2f"
          % (args.test, np.sqrt(((p - y) ** 2).mean()), r2,
             np.median(np.abs(p - y) / np.maximum(np.abs(y), 1e-3))))

    np.savez(os.path.join(PROJ, "data", "ml", "pinn_%s.npz" % args.test),
             y=y, pred=p, lam=args.lam, nwin=nwin, nx=nx, nzs=nzs,
             x=mte["x"], H=mte["H"], dep=mte["dep"], k=args.k, dz=args.dz)
    print("已写 data/ml/pinn_%s.npz" % args.test)


if __name__ == "__main__":
    main()
