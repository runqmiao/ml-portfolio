#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""200_lstm_from_scratch.py —— 从零跑一遍 LSTM（单断面 · r11 数据 · 教学用）

这份脚本把「读数据 → 造特征 → 滑时间窗 → 定义模型 → 训练 → 评估 → 画图」
写在一个文件里，不 import 项目里的其他脚本，读完就能照着改。

数据：celt-residual-nn/data/ml/schism_2dv_r11.npz（刚跑完的 SCHISM 2DV r11 断面）
  u    (240, 203, 61) 沿断面流速 m/s（深→浅为正；层 0 贴底、层 60 贴表）
  z    (240, 203, 61) 水面以下深度 m
  elev (240, 203)     水面起伏 m
  t    (240,)         时间 天（1 h/帧，0.042 → 10.0 d）
  x_km (203,)  H (203,)  nx  nz  ux_hat  uy_hat

任务（跟主线 147_train_lstm.py 同一套思路，只是简化成单断面、不用 CELT/N² 特征）：
  输入 = 某格点过去 k 帧的 |u|（k=12 帧 = 12 h，shape (k, 1)）
         + 4 个静态特征（x/x_max, H/1000, z/H, 坡度°）
  输出 = 下一帧该格点的 |u|（按全断面 P95 归一化）

切分：按时间留出 —— 目标时刻 < 7 d 的窗口训练，≥ 7 d 的窗口测试（最后 3 天）。
      （不是说这是最好的切分，只是单断面下最干净的一种：测试段模型一秒都没见过。）

用法：
  /Users/miaorunqiao/anaconda3/envs/celt_env/bin/python 200_lstm_from_scratch.py
  ... --epochs 30 --k 12 --dz 4 --test-day 7.0
"""
import argparse
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Hiragino Sans GB", "PingFang HK", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
DEFAULT_DATA = ("/Users/miaorunqiao/mrq/mrqq/haixing/Linear_Internal_Wave_model/"
                "new/celt-residual-nn/data/ml/schism_2dv_r11.npz")
DEFAULT_FIG = os.path.join(PROJ, "results", "lstm_from_scratch_练手.png")


class LSTMNet(nn.Module):
    """2 层 LSTM 读 k 步序列 → 取最后一步的 hidden → 拼静态特征 → MLP 出 1 个数。"""

    def __init__(self, k, nf, hid=64):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hid, num_layers=2,
                            batch_first=True, dropout=0.1)
        self.head = nn.Sequential(
            nn.Linear(hid + nf, 128), nn.SiLU(),
            nn.Linear(128, 128), nn.SiLU(),
            nn.Linear(128, 1),
        )

    def forward(self, seq, static):
        out, _ = self.lstm(seq)                    # (B, k, hid)
        h = torch.cat([out[:, -1], static], 1)     # 最后一步 + 静态
        return self.head(h).squeeze(-1)


def r2(p, y):
    """R²：1 - 残差平方和 / 总平方和（归一化单位）。"""
    return 1.0 - float(((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--k", type=int, default=12, help="回看的帧数（1 h/帧 → k=12 就是 12 h）")
    ap.add_argument("--dz", type=int, default=1,
                    help="每 dz 层取 1 层：1=全部 61 层（默认，~7.5 min/30 epoch）；4=16 层（快 4 倍，垂向会一块一块）")
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-day", type=float, default=7.0, help="目标时刻 ≥ 它 的窗口当测试集")
    ap.add_argument("--out", default=DEFAULT_FIG)
    args = ap.parse_args()

    # ------------------------------------------------------------------ 1. 读数据
    d = np.load(args.data)
    u = np.abs(d["u"].astype("f4"))        # 目标：|u|（和主线 147 一样）
    z = d["z"].astype("f4")
    t = d["t"].astype(float)
    x = d["x_km"].astype(float)
    H = d["H"].astype(float)
    T, nx, nz = u.shape
    print("[1] 数据 %s" % args.data)
    print("    u %s | t %.2f → %.2f d（%.1f h/帧）| x %.0f → %.0f km | H %.0f → %.0f m"
          % (u.shape, t[0], t[-1], (t[1] - t[0]) * 24, x[0], x[-1], H[0], H[-1]))
    print("    |u| 范围 %.3f ~ %.3f m/s，P95 = %.3f" % (u.min(), u.max(), np.percentile(u, 95)))

    # ------------------------------------------------------------------ 2. 层抽样 + 静态特征
    iz = np.arange(0, nz, args.dz)
    u = u[:, :, iz]                         # (T, nx, nzs)
    nzs = len(iz)
    dep = z.mean(0)[:, iz]                  # (nx, nzs) 平均深度（深度正向下，k=0 在底）

    kk = 5
    Hs = np.convolve(H, np.ones(2 * kk + 1) / (2 * kk + 1), mode="same")
    Hs[:kk] = H[:kk]; Hs[-kk:] = H[-kk:]
    slp = np.degrees(np.arctan(-np.gradient(Hs, x * 1000.0)))   # 上坡为正的坡度°

    static = np.stack([
        np.repeat((x / x.max())[:, None], nzs, 1),   # 0  x/x_max
        np.repeat((H / 1000.0)[:, None], nzs, 1),    # 1  H/1000
        dep / H[:, None],                             # 2  z/H
        np.repeat(slp[:, None], nzs, 1),              # 3  坡度°
    ], -1).astype("f4")                               # (nx, nzs, 4)
    nf = static.shape[-1]
    print("[2] 层抽样 dz=%d → %d 层；静态特征 %d 个" % (args.dz, nzs, nf))

    # ------------------------------------------------------------------ 3. 归一化 + 滑窗
    sc = float(np.percentile(u, 95))
    un = u / sc
    k = args.k
    nwin = T - k
    X = np.stack([un[i:i + k] for i in range(nwin)])   # (nwin, k, nx, nzs)
    Y = un[k:].copy()                                   # (nwin, nx, nzs) 目标帧
    t_end = t[k:]                                       # 每个窗口的目标时刻
    X = X.transpose(0, 2, 3, 1).reshape(-1, k)          # (rows, k)
    Y = Y.reshape(-1)                                   # (rows,)
    S = np.tile(static.reshape(-1, nf), (nwin, 1))      # (rows, nf)
    print("[3] 滑窗 k=%d → nwin=%d；样本 %d（= %d 窗 × %d x × %d 层）"
          % (k, nwin, len(Y), nwin, nx, nzs))

    # 时间留出：窗口的目标时刻 >= test_day → 测试
    is_te = np.repeat(t_end >= args.test_day, nx * nzs)
    Xtr, Str, Ytr = X[~is_te], S[~is_te], Y[~is_te]
    Xte, Ste, Yte = X[is_te], S[is_te], Y[is_te]
    mu, sd = Str.mean(0), Str.std(0) + 1e-8
    Str = (Str - mu) / sd
    Ste = (Ste - mu) / sd
    print("    训练 %d 行（目标 t < %.1f d）| 测试 %d 行（t ≥ %.1f d）"
          % (len(Ytr), args.test_day, len(Yte), args.test_day))

    # ------------------------------------------------------------------ 4. 模型 + 优化器
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(args.seed)
    net = LSTMNet(k, nf).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    rng = np.random.default_rng(args.seed)
    print("[4] 设备 %s | 参数量 %d" % (dev, sum(p.numel() for p in net.parameters())))

    def predict(Xa, Sa):
        net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(Xa), args.batch):
                xb = torch.tensor(Xa[i:i + args.batch], dtype=torch.float32, device=dev).unsqueeze(-1)
                fb = torch.tensor(Sa[i:i + args.batch], dtype=torch.float32, device=dev)
                out.append(net(xb, fb).cpu().numpy())
        return np.concatenate(out)

    # ------------------------------------------------------------------ 5. 训练
    hist_mse, hist_r2 = [], []
    for ep in range(1, args.epochs + 1):
        net.train()
        perm = rng.permutation(len(Ytr))
        tot = 0.0
        t0 = time.time()
        for i in range(0, len(Ytr), args.batch):
            idx = perm[i:i + args.batch]
            xb = torch.tensor(Xtr[idx], dtype=torch.float32, device=dev).unsqueeze(-1)
            fb = torch.tensor(Str[idx], dtype=torch.float32, device=dev)
            yb = torch.tensor(Ytr[idx], dtype=torch.float32, device=dev)
            opt.zero_grad()
            loss = ((net(xb, fb) - yb) ** 2).mean()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        p = predict(Xte, Ste)
        hist_mse.append(tot / len(Ytr)); hist_r2.append(r2(p, Yte))
        print("[5] ep %2d/%d  train_mse %.5f  test_R2 %.4f  (%.1fs)"
              % (ep, args.epochs, hist_mse[-1], hist_r2[-1], time.time() - t0), flush=True)

    # ------------------------------------------------------------------ 6. 评估
    pred_te = predict(Xte, Ste)
    print("\n[6] 测试集（t ≥ %.1f d）" % args.test_day)
    print("    LSTM          RMSE %.4f (%.4f m/s)  R² %.4f"
          % (np.sqrt(((pred_te - Yte) ** 2).mean()),
             np.sqrt(((pred_te - Yte) ** 2).mean()) * sc, r2(pred_te, Yte)))
    print("    持续性基线    RMSE %.4f  R² %.4f（拿上一帧的 |u| 当预测）"
          % (np.sqrt(((Xte[:, -1] - Yte) ** 2).mean()), r2(Xte[:, -1], Yte)))
    print("    均值基线      R² %.4f（拿训练集平均当预测）"
          % r2(np.full_like(Yte, Ytr.mean()), Yte))

    # ------------------------------------------------------------------ 7. 画图
    # 全深度 |u| 跨 3 个量级（深层 ~0.01，表层尖峰 1.2），线性色标会把深层压成全黑
    # → 全深度用幂律色标 PowerNorm(gamma=0.25)；另给 0–500 m 放大用线性色标
    from matplotlib.colors import PowerNorm, Normalize
    pred_all = predict(X, S).reshape(nwin, nx, nzs)
    Y3 = Y.reshape(nwin, nx, nzs)
    i_last = nwin - 1                                   # 最后一帧（t = 10 d）
    truth = Y3[i_last] * sc
    predf = pred_all[i_last] * sc
    err = predf - truth

    j50 = int(np.argmin(np.abs(x - 50.0)))
    ts_true = Y3[:, j50, -1] * sc
    ts_pred = pred_all[:, j50, -1] * sc

    X2 = np.broadcast_to(x[:, None], dep.shape)
    vmax = float(np.ceil(np.percentile(truth, 99.5) * 10) / 10)   # ≈1.2
    zm = dep <= 500
    zmax = 0.25                                        # 0–500 m 放大面板的线性色标上限
    ev = float(np.ceil(np.percentile(np.abs(err), 99.5) * 100) / 100)
    ev_z = float(np.ceil(np.percentile(np.abs(err[zm]), 99.5) * 100) / 100)

    fig, ax = plt.subplots(3, 3, figsize=(18, 13.5), layout="constrained")

    def fld(a, G, title, norm, cmap="magma", clabel="|u| / (m/s)",
            zoom=False, extend="neither"):
        # 放大面板不遮罩，只靠 set_ylim 裁切（遮罩会把 500 m 边界的格子抽成白条）
        pc = a.pcolormesh(X2.T, dep.T, G.T, norm=norm, cmap=cmap, shading="nearest")
        fig.colorbar(pc, ax=a, pad=0.01, extend=extend).set_label(clabel, fontsize=8.5)
        if zoom:
            a.fill_between(x, H, 500, where=(H < 500), color="#c9c9c9", lw=0)
            a.set_ylim(500, 0)
        else:
            a.fill_between(x, H, H.max() * 1.02, color="#c9c9c9", lw=0)
            a.set_ylim(H.max() * 1.02, 0)
        a.plot(x, H, "k", lw=0.8)
        a.set_xlim(0, x[-1])
        a.set_xlabel("x / km"); a.set_ylabel("深度 / m"); a.set_title(title, fontsize=11)

    a = ax[0, 0]
    a.plot(hist_mse, color="#1f4e79", lw=1.6, label="train MSE")
    a.set_xlabel("epoch"); a.set_ylabel("训练 MSE（归一化）", color="#1f4e79")
    a2 = a.twinx(); a2.plot(hist_r2, color="#b03a2e", lw=1.4, label="test R²")
    a2.set_ylabel("测试 R²", color="#b03a2e")
    a.set_title("(a) 训练曲线", fontsize=11)

    pn = PowerNorm(gamma=0.25, vmin=0, vmax=vmax)
    fld(ax[0, 1], truth, "(b) 真值 |u|，t = %.2f d（全深度，幂律色标 γ=0.25）" % t_end[i_last], pn)
    fld(ax[0, 2], predf, "(c) LSTM 预测 |u|，同帧（同色标）", pn)
    fld(ax[1, 0], err, "(d) 误差 = 预测 − 真值（全深度，±%.2f）" % ev,
        Normalize(-ev, ev), "RdBu_r", "误差 / (m/s)")
    fld(ax[1, 1], truth, "(e) 真值 0–500 m 放大（线性 0–%.2f，超出饱和）" % zmax,
        Normalize(0, zmax), zoom=True, extend="max")
    fld(ax[1, 2], predf, "(f) 预测 0–500 m 放大（同色标）",
        Normalize(0, zmax), zoom=True, extend="max")
    fld(ax[2, 0], err, "(g) 误差 0–500 m 放大（±%.2f）" % ev_z,
        Normalize(-ev_z, ev_z), "RdBu_r", "误差 / (m/s)", zoom=True, extend="both")

    a = ax[2, 1]
    a.plot(t_end, ts_true, color="k", lw=1.4, label="真值")
    a.plot(t_end, ts_pred, color="#b03a2e", lw=1.0, ls="--", label="LSTM")
    a.axvline(args.test_day, color="#888", ls=":", lw=0.9)
    a.set_xlabel("t / 天"); a.set_ylabel("|u| / (m/s)")
    a.set_title("(h) x≈50 km 表层 |u| 时间序列（虚线=测试起点）", fontsize=11)
    a.legend(fontsize=8)

    a = ax[2, 2]
    sub = np.arange(0, len(Yte), max(1, len(Yte) // 4000))
    a.scatter(Yte[sub] * sc, pred_te[sub] * sc, s=1.5, alpha=0.25, color="#1f4e79")
    lim = max(Yte[sub].max(), pred_te[sub].max()) * sc * 1.05
    a.plot([0, lim], [0, lim], "k--", lw=1)
    a.set_xlabel("真值 |u| / (m/s)"); a.set_ylabel("预测 |u| / (m/s)")
    a.set_title("(i) 测试集散点 pred vs truth", fontsize=11)

    fig.suptitle("从零 LSTM（单断面 r11，dz=%d → %d 层，时间留出 t≥%.0f d）：测试 R² = %.3f"
                 % (args.dz, nzs, args.test_day, r2(pred_te, Yte)), fontsize=13)
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print("\n[7] 图已写：%s" % args.out)


if __name__ == "__main__":
    main()