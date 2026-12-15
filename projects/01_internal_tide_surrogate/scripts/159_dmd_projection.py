# -*- coding: utf-8 -*-
"""159_dmd_projection.py —— 判别 free 外推失败的成因：幅值发散 vs 相位漂移。

前两轮的发现：
  * 157 正向 DMD free 外推：检验段 相关 0.824 / 均值比 2.93（幅值炸了，形状还活）
  * 158 fb-DMD 实现不佳（特征值匹配有 bug），不再采用

本脚本只做一件干净的事：把 |λ| 强行投到单位圆（|λ|=1），其余全不变。
  * 若投影后 free 外推恢复正常 → 失败纯属幅值发散（有限样本偏差），
    说明「算子结构正确，只是增长率估偏了」，这是可修正的技术问题
  * 若投影后仍然崩 → 失败是相位漂移（相位误差随步数累积），
    说明「线性外推在这个时长上根本不行」，这是原理性边界

顺带修正标定：能量标定只在屏蔽区内算（x<30km 占 12% 点却 29.5% 能量）。

用法：159_dmd_projection.py [--split 60] [--rank 60] [--skip 30]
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
    args = ap.parse_args()

    s = np.load(os.path.join(PROJ, "data", "ml", "schism_2dv_tja1.npz"))
    u, t, x, H = s["u"], s["t"], s["x_km"], s["H"]
    T, nx, nz = u.shape
    dt = t[1] - t[0]
    X = u.reshape(T, -1).T.astype("f8")
    sp = args.split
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
    print("rank=%d  训练 %d 帧  M2 模态 %d 个" % (r, sp, near.sum()))
    print("M2 模态 |λ|: " + " ".join("%.4f" % v for v in np.abs(lam[near])))

    Phin = Phi[:, near]
    b0 = np.linalg.lstsq(Phi, X[:, 0], rcond=None)[0][near]

    variants = {
        "原始": lam[near],
        "投单位圆": lam[near] / np.abs(lam[near]),
    }
    amps = {}
    for name, l in variants.items():
        Xf = Phin @ (l[:, None] ** np.arange(T)[None, :] * b0[:, None])
        amps[name] = (Xf, m2_amp(Xf.T.reshape(T, nx, nz).real, t))

    # 屏蔽区能量标定（训练窗）
    def sc_energy(name):
        Xf = amps[name][0]
        a = Xf[:, :sp][mask]
        b = X[:, :sp][mask]
        return np.sqrt((b ** 2).sum() / (a ** 2).sum())

    print("\n%-12s %-8s %7s %9s %10s %8s %8s"
          % ("方案", "区段", "相关", "重标RMSE", "区域能标RMSE", "均值比", "标定系数"))
    res = {}
    for name in variants:
        sc = sc_energy(name)
        for seg, (i0, i1) in [("训练段", (0, sp)), ("检验段", (sp, T))]:
            A = m2_amp(u[i0:i1], t[i0:i1])[keep]
            Xf = amps[name][0]
            B = m2_amp(Xf.T.reshape(T, nx, nz).real[i0:i1], t[i0:i1])[keep]
            rr = np.corrcoef(A.ravel(), B.ravel())[0, 1]
            st = (A * B).sum() / (B ** 2).sum()
            rm = np.sqrt(((A - B * st) ** 2).mean())
            rma = np.sqrt(((A - B * sc) ** 2).mean())
            res[(name, seg)] = (rr, rm, rma, B.mean() / A.mean(), sc)
            print("%-12s %-8s %7.3f %9.4f %10.4f %8.2f %8.2f"
                  % (name, seg, rr, rm, rma, B.mean() / A.mean(), sc))

    # 相位误差诊断：把检验段的重建相位与真值相位对齐后比幅值
    print("\n相位诊断（检验段，用最优标定后仍残留多少误差）：")
    for name in variants:
        rr, rm, rma, mr, sc = res[(name, "检验段")]
        print("  %-12s 相关系数 %.3f —— 形状%s" % (name, rr, "仍对得上" if rr > .8 else "已失配"))

    # 图
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.8))
    iz = nz // 2
    ax[0].plot(t, u[:, :, iz].mean(1), "k-", lw=2, label="SCHISM")
    for name, c_ in [("原始", "b"), ("投单位圆", "r")]:
        ax[0].plot(t, amps[name][0].T.reshape(T, nx, nz).real[:, :, iz].mean(1),
                   c_ + "--", lw=1.4, label=name)
    ax[0].axvline(t[sp], color="gray", ls=":", lw=1.5)
    ax[0].set_xlabel("时间 (天)"); ax[0].set_ylabel("中层断面平均 u (m/s)")
    ax[0].set_title("断面平均流速：投影前后"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)

    At = m2_amp(u[sp:], t[sp:])[keep]
    Amax = At.max()
    for name, c_ in [("原始", "b"), ("投单位圆", "r")]:
        Xf = amps[name][0]
        B = m2_amp(Xf.T.reshape(T, nx, nz).real[sp:], t[sp:])[keep]
        Amax = max(Amax, B.max())
        rr = np.corrcoef(At.ravel(), B.ravel())[0, 1]
        ax[1].scatter(At.ravel(), B.ravel(), s=5, alpha=.3, c=c_, label="%s r=%.3f" % (name, rr))
    lim = [0, Amax * 1.05]
    ax[1].plot(lim, lim, "k--", lw=1.2); ax[1].set_xlim(lim); ax[1].set_ylim(lim)
    ax[1].set_xlabel("SCHISM M2 (m/s)"); ax[1].set_ylabel("骨架 M2 (m/s)")
    ax[1].set_title("检验段散点"); ax[1].legend(fontsize=9); ax[1].grid(alpha=.3)

    # |λ| 分布
    ax[2].hist(np.abs(lam), bins=30, color="gray", alpha=.6, label="全部模态")
    ax[2].hist(np.abs(lam[near]), bins=10, color="b", alpha=.8, label="M2 频段")
    ax[2].axvline(1.0, color="r", ls="--", lw=1.5)
    ax[2].set_xlabel("|λ|"); ax[2].set_ylabel("模态数")
    ax[2].set_title("本征值模长分布"); ax[2].legend(fontsize=9)

    plt.tight_layout()
    o = os.path.join(PROJ, "results", "tja1_dmd_projection.png")
    plt.savefig(o, dpi=140, bbox_inches="tight")
    print("\n已写", o)


if __name__ == "__main__":
    main()
