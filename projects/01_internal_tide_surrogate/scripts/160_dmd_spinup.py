# -*- coding: utf-8 -*-
"""160_dmd_spinup.py —— 验证 free 外推失败的真正成因：初值处于 spin-up 期。

159 的反直觉结果
---------------
把 M2 模态的 |λ| 强行投到 1（消除所有增长）后，均值比从 2.93 塌到 0.05。
说明 |λ| 略大于 1 不是在"拟合物理增长"，而是在**补偿初值太小**：
训练段首帧（t=0.06 天）还处在模式 spin-up 期，振幅远低于稳态，
DMD 只能用正的增长率把 60 步"顶"上去，歪打正着对上了检验段幅值。

本脚本的判别设计
------------
用训练段**末帧**（已达稳态）做初值 b，而不是首帧。三个对照：

  A 稳态初值 + 原始 λ        ：若恢复到与 157 的 reproj 相当 → 证明首帧是祸根
  B 稳态初值 + 投影 λ        ：检验稳态下 |λ|>1 是否还有必要
  C 首帧初值 + 原始 λ（对照） ：157 的 free 模式

标定系数也改用**稳态段**（训练窗后 1/3）的区域能量，避开 spin-up。

用法：160_dmd_spinup.py [--split 60] [--rank 60] [--skip 30] [--warm 30]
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
    ap.add_argument("--split", type=int, default=60)
    ap.add_argument("--rank", type=int, default=60)
    ap.add_argument("--skip", type=float, default=30.0)
    ap.add_argument("--band", type=float, default=0.3)
    ap.add_argument("--warm", type=int, default=30, help="认为已达稳态的帧号")
    args = ap.parse_args()

    s = np.load(os.path.join(PROJ, "data", "ml", "schism_2dv_tja1.npz"))
    u, t, x, H = s["u"], s["t"], s["x_km"], s["H"]
    T, nx, nz = u.shape
    dt = t[1] - t[0]
    X = u.reshape(T, -1).T.astype("f8")
    sp, wa = args.split, args.warm
    keep = x >= args.skip
    mask = np.zeros(nx * nz, bool)
    for i in range(nx):
        mask[i * nz:(i + 1) * nz] = keep[i]

    X1, X2 = X[:, 0:sp - 1], X[:, 1:sp]
    U, S, Vh = np.linalg.svd(X1, full_matrices=False)
    r = min(args.rank, len(S))
    Ur, Sr, Vr = U[:, :r], S[:r], Vh[:r].conj().T
    Atil = Ur.conj().T @ X2 @ Vr @ np.diag(1 / Sr)
    lam, W = np.linalg.eig(Atil)
    Phi = X2 @ Vr @ np.diag(1 / Sr) @ W
    freq = np.angle(lam) / (2 * np.pi * dt)
    near = np.abs(np.abs(freq) - F_M2) < args.band
    Phin = Phi[:, near]

    # 首帧 vs 稳态帧的幅值对比（说明 spin-up 有多严重）
    a0 = np.abs(X[:, 0][mask]).mean()
    aw = np.abs(X[:, wa][mask]).mean()
    print("屏蔽区平均 |u|：首帧 %.4f m/s   第 %d 帧 %.4f m/s   比值 %.2f"
          % (a0, wa, aw, aw / a0))

    pinv = np.linalg.pinv(Phin)
    b0 = pinv @ X[:, 0]
    bw = pinv @ X[:, wa]

    variants = {
        "A 稳态初值+原始λ": (bw, lam[near], wa),
        "B 稳态初值+投影λ": (bw, lam[near] / np.abs(lam[near]), wa),
        "C 首帧初值+原始λ": (b0, lam[near], 0),
    }

    # 稳态段能量标定（训练窗后 1/3）
    w0, w1 = sp - sp // 3, sp

    print("\n%-18s %-8s %7s %9s %10s %8s %8s"
          % ("方案", "区段", "相关", "重标RMSE", "稳态能标RMSE", "均值比", "标定系数"))
    res = {}
    recs = {}
    for name, (b, l, t0) in variants.items():
        k = np.arange(T) - t0
        Xf = Phin @ (l[:, None] ** k[None, :] * b[:, None])
        Xf[:, :max(t0, 0)] = np.nan
        recs[name] = Xf
        a = Xf[:, w0:w1][mask]
        bb = X[:, w0:w1][mask]
        sc = np.sqrt((bb ** 2).sum() / (a ** 2).sum())
        for seg, (i0, i1) in [("训练段", (max(t0, wa), sp)), ("检验段", (sp, T))]:
            A = m2_amp(u[i0:i1], t[i0:i1])[keep]
            B = m2_amp(Xf.T.reshape(T, nx, nz).real[i0:i1], t[i0:i1])[keep]
            rr = np.corrcoef(A.ravel(), B.ravel())[0, 1]
            st = (A * B).sum() / (B ** 2).sum()
            rm = np.sqrt(((A - B * st) ** 2).mean())
            rma = np.sqrt(((A - B * sc) ** 2).mean())
            res[(name, seg)] = (rr, rm, rma, B.mean() / A.mean(), sc)
            print("%-18s %-8s %7.3f %9.4f %10.4f %8.2f %8.2f"
                  % (name, seg, rr, rm, rma, B.mean() / A.mean(), sc))

    # 图
    fig, ax = plt.subplots(1, 3, figsize=(17.5, 4.8))
    iz = nz // 2
    ax[0].plot(t, u[:, :, iz].mean(1), "k-", lw=2, label="SCHISM")
    cols = {"A 稳态初值+原始λ": "b", "B 稳态初值+投影λ": "r", "C 首帧初值+原始λ": "g"}
    for name in variants:
        ax[0].plot(t, np.nanmean(recs[name].T.reshape(T, nx, nz).real[:, :, iz], 1),
                   cols[name] + "--", lw=1.3, label=name)
    ax[0].axvline(t[sp], color="gray", ls=":", lw=1.4)
    ax[0].axvspan(t[0], t[wa], color="orange", alpha=.15)
    ax[0].set_xlabel("时间 (天)"); ax[0].set_ylabel("中层断面平均 u (m/s)")
    ax[0].set_title("初值选取对 free 外推的影响"); ax[0].legend(fontsize=7.5); ax[0].grid(alpha=.3)

    At = m2_amp(u[sp:], t[sp:])[keep]
    Amax = At.max()
    for name in variants:
        B = m2_amp(recs[name].T.reshape(T, nx, nz).real[sp:], t[sp:])[keep]
        Amax = max(Amax, B.max())
        rr = np.corrcoef(At.ravel(), B.ravel())[0, 1]
        ax[1].scatter(At.ravel(), B.ravel(), s=4, alpha=.25, c=cols[name],
                      label="%s r=%.3f" % (name[:6], rr))
    lim = [0, Amax * 1.05]
    ax[1].plot(lim, lim, "k--", lw=1.2); ax[1].set_xlim(lim); ax[1].set_ylim(lim)
    ax[1].set_xlabel("SCHISM M2 (m/s)"); ax[1].set_ylabel("骨架 M2 (m/s)")
    ax[1].set_title("检验段散点"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)

    # spin-up 诊断：屏蔽区平均 |u| 随时间
    ax[2].plot(t, np.abs(u[:, :, :]).mean((1, 2)), "k-", lw=1.5, label="全断面")
    ax[2].plot(t, np.abs(u[:, keep, :]).mean((1, 2)), "b-", lw=1.5, label="屏蔽区")
    ax[2].axvspan(t[0], t[wa], color="orange", alpha=.15, label="spin-up")
    ax[2].set_xlabel("时间 (天)"); ax[2].set_ylabel("平均 |u| (m/s)")
    ax[2].set_title("模式 spin-up 过程"); ax[2].legend(fontsize=8); ax[2].grid(alpha=.3)

    plt.tight_layout()
    o = os.path.join(PROJ, "results", "tja1_dmd_spinup.png")
    plt.savefig(o, dpi=140, bbox_inches="tight")
    print("\n已写", o)


if __name__ == "__main__":
    main()
