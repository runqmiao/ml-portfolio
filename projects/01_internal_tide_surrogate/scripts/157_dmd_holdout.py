# -*- coding: utf-8 -*-
"""157_dmd_holdout.py —— DMD-M2 骨架的时间留出验证。

156 的结果是样本内（120 帧全部参与 SVD），0.997 的空间相关可能来自过拟合。
本脚本用前 k 帧估 DMD，后 T-k 帧做检验，两种模式：

  free      只用训练段首帧投影 b，然后靠 λ 外推到底 —— 检验线性算子能否预测
  reproj    算子仍从训练段估，但每帧用该帧真值重新投影 b —— 检验算子结构可迁移性

评估口径同 156：只保留 M2 频段模态，重建后做 M2 谐波拟合，比真值振幅。

用法：157_dmd_holdout.py [--split 60] [--rank 60] [--skip 30]
"""
import argparse, os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
for _p in ['/System/Library/Fonts/PingFang.ttc']:
    try: _fm.fontManager.addfont(_p)
    except Exception: pass
plt.rcParams['font.sans-serif'] = ['PingFang SC', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
F_M2 = 1.0 / (12.42 / 24.0)


def m2_amp(u, t):
    om = 2 * np.pi / (12.42 / 24)
    X = np.stack([np.cos(om * t), np.sin(om * t)], 1)
    B = np.linalg.lstsq(X, u.reshape(len(t), -1), rcond=None)[0]
    return np.hypot(B[0], B[1]).reshape(u.shape[1], u.shape[2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=int, default=60, help="前 k 帧训练")
    ap.add_argument("--rank", type=int, default=60)
    ap.add_argument("--skip", type=float, default=30.0)
    ap.add_argument("--band", type=float, default=0.3)
    args = ap.parse_args()

    s = np.load(os.path.join(PROJ, "data", "ml", "schism_2dv_tja1.npz"))
    u, t, x, H = s["u"], s["t"], s["x_km"], s["H"]
    T, nx, nz = u.shape
    dt = t[1] - t[0]
    X = u.reshape(T, -1).T.astype("f8")

    tr, te = slice(0, args.split), slice(args.split, T)
    X1, X2 = X[:, 0:args.split - 1], X[:, 1:args.split]
    U, S, Vh = np.linalg.svd(X1, full_matrices=False)
    r = min(args.rank, len(S))
    Ur, Sr, Vr = U[:, :r], S[:r], Vh[:r].conj().T
    Atil = Ur.conj().T @ X2 @ Vr @ np.diag(1 / Sr)
    lam, W = np.linalg.eig(Atil)
    Phi = X2 @ Vr @ np.diag(1 / Sr) @ W
    freq = np.angle(lam) / (2 * np.pi * dt)
    near = np.abs(np.abs(freq) - F_M2) < args.band

    print("训练 %d 帧  检验 %d 帧  rank=%d  M2 模态 %d 个"
          % (args.split, T - args.split, r, near.sum()))
    print("训练段 |λ| 中位数 %.4f；M2 频段 |λ| 范围 %.4f–%.4f"
          % (np.median(np.abs(lam)), np.abs(lam[near]).min(), np.abs(lam[near]).max()))

    Phin, lmn = Phi[:, near], lam[near]
    k = np.arange(T)

    # 模式 A：纯外推 —— b 固定为训练段首帧
    b0 = np.linalg.lstsq(Phi, X[:, 0], rcond=None)[0]
    Xa = Phin @ (lmn[:, None] ** k[None, :] * b0[near, None])

    # 模式 B：每帧重投影
    Xb = np.zeros_like(Xa)
    Phin_pinv = np.linalg.pinv(Phin)
    for i in range(T):
        bi = Phin_pinv @ X[:, i]
        Xb[:, i] = Phin @ (lmn ** (i - k[i]) * bi)   # 只用该帧自身，不推进

    keep = x >= args.skip

    def seg_amps(pred, i0, i1):
        """在指定时间窗内分别对真值和重建做 M2 拟合"""
        tu = t[i0:i1]
        a_t = m2_amp(u[i0:i1], tu)[keep]
        a_p = m2_amp(pred.T.reshape(T, nx, nz).real[i0:i1], tu)[keep]
        return a_t, a_p

    def score(pred, i0, i1):
        A, B = seg_amps(pred, i0, i1)
        rr = np.corrcoef(A.ravel(), B.ravel())[0, 1]
        sc = (A * B).sum() / (B ** 2).sum()
        rm = np.sqrt(((A - B * sc) ** 2).mean())
        return rr, rm, B.mean() / A.mean(), sc

    print("\n%-14s %-8s %8s %8s %8s %8s" % ("模式", "区段", "相关", "重标RMSE", "均值比", "标定系数"))
    out = {}
    for name, pred in [("free 外推", Xa), ("reproj 重投影", Xb)]:
        for seg, (i0, i1) in [("训练段", (0, args.split)), ("检验段", (args.split, T))]:
            rr, rm, mr, sc = score(pred, i0, i1)
            out[(name, seg)] = (rr, rm, mr, sc)
            print("%-14s %-8s %8.3f %8.4f %8.2f %8.2f" % (name, seg, rr, rm, mr, sc))

    # 图
    fig = plt.figure(figsize=(18, 8))
    gs = fig.add_gridspec(2, 3, hspace=.34, wspace=.26)
    zn = np.linspace(0, 1, nz)

    amp_true = m2_amp(u, t)
    amp_a = m2_amp(Xa.T.reshape(T, nx, nz).real, t)
    amp_b = m2_amp(Xb.T.reshape(T, nx, nz).real, t)

    ax = fig.add_subplot(gs[0, 0])
    iz = nz // 2
    Ua = Xa.T.reshape(T, nx, nz).real
    Ub = Xb.T.reshape(T, nx, nz).real
    ax.plot(t, u[:, :, iz].mean(1), "k-", lw=2, label="SCHISM")
    ax.plot(t, Ua[:, :, iz].mean(1), "b--", lw=1.5, label="free")
    ax.plot(t, Ub[:, :, iz].mean(1), "g-.", lw=1.5, label="reproj")
    ax.axvline(t[args.split], color="r", ls=":", lw=1.5, label="训练/检验分界")
    ax.set_xlabel("时间 (天)"); ax.set_ylabel("断面平均 u (m/s)")
    ax.set_title("中层断面平均流速时序"); ax.legend(fontsize=8); ax.grid(alpha=.3)

    ax = fig.add_subplot(gs[0, 1])
    At, Aa = seg_amps(Xa, args.split, T)
    _, Ab = seg_amps(Xb, args.split, T)
    ax.plot(x[keep], At[:, nz // 2], "k-", lw=2, label="SCHISM")
    ax.plot(x[keep], Aa[:, nz // 2], "b--", lw=1.6, label="free")
    ax.plot(x[keep], Ab[:, nz // 2], "g-.", lw=1.6, label="reproj")
    ax.axvspan(0, args.skip, color="gray", alpha=.25)
    ax.set_xlabel("x (km)"); ax.set_ylabel("中层 M2 振幅 (m/s)")
    ax.set_title("检验段沿断面振幅"); ax.legend(fontsize=8); ax.grid(alpha=.3)

    ax = fig.add_subplot(gs[0, 2])
    A = At
    for B, c_, lab in [(Aa, "b", "free"), (Ab, "g", "reproj")]:
        rr = np.corrcoef(A.ravel(), B.ravel())[0, 1]
        ax.scatter(A.ravel(), B.ravel(), s=5, alpha=.3, c=c_, label="%s r=%.3f" % (lab, rr))
    lim = [0, A.max() * 1.05]
    ax.plot(lim, lim, "k--", lw=1.2); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("SCHISM M2 (m/s)"); ax.set_ylabel("骨架 M2 (m/s)")
    ax.set_title("检验段散点"); ax.legend(fontsize=9); ax.grid(alpha=.3)

    ax = fig.add_subplot(gs[1, 0])
    p = ax.pcolormesh(x[keep], zn, At.T, shading="auto", cmap="viridis")
    ax.invert_yaxis(); ax.set_title("SCHISM 检验段平均"); ax.set_xlabel("x (km)"); ax.set_ylabel("z/H")
    plt.colorbar(p, ax=ax)

    ax = fig.add_subplot(gs[1, 1])
    p = ax.pcolormesh(x[keep], zn, Ab.T, shading="auto", cmap="viridis")
    ax.invert_yaxis(); ax.set_title("reproj 检验段平均"); ax.set_xlabel("x (km)"); ax.set_ylabel("z/H")
    plt.colorbar(p, ax=ax)

    ax = fig.add_subplot(gs[1, 2])
    p = ax.pcolormesh(x[keep], zn, Aa.T, shading="auto", cmap="viridis")
    ax.invert_yaxis(); ax.set_title("free 检验段平均"); ax.set_xlabel("x (km)"); ax.set_ylabel("z/H")
    plt.colorbar(p, ax=ax)

    o = os.path.join(PROJ, "results", "tja1_dmd_holdout.png")
    plt.savefig(o, dpi=140, bbox_inches="tight")
    print("\n已写", o)


if __name__ == "__main__":
    main()
