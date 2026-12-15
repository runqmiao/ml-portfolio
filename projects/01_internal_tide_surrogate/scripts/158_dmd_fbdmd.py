# -*- coding: utf-8 -*-
"""158_dmd_fbdmd.py —— forward-backward DMD 修正 |λ| 偏大，并检验无真值标定。

问题
----
156/157 里训练段 |λ| 中位数 1.019 > 1，60 步后放大 3.1 倍，free 外推发散。
这是有限样本下 DMD 的经典偏差，不是物理增长。

做法
----
1. forward-backward DMD（Dawson et al. 2016）：
   先正向估 A_f = X2 X1^+，再反向估 A_b = X1 X2^+，取组合算子
   A = (A_f A_b^{-1})^{1/2}，本征值模长偏差可压到 O(dt^2)，恢复中性谱。
2. 标定系数不靠真值：只用「观测窗」内该断面已知的若干时间点估一个标量，
   或用能量匹配（观测窗内骨架能量 = 真值能量），检验能否逼近重标定结果。

用法：158_dmd_fbdmd.py [--split 60] [--rank 60] [--skip 30]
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


def dmd_fb(X1, X2, r):
    """forward-backward DMD。返回 lam, Phi, 以及正向/反向的谱用于对比。"""
    U, S, Vh = np.linalg.svd(X1, full_matrices=False)
    Ur, Sr, Vr = U[:, :r], S[:r], Vh[:r].conj().T
    Af = Ur.conj().T @ X2 @ Vr @ np.diag(1 / Sr)

    U2, S2, Vh2 = np.linalg.svd(X2, full_matrices=False)
    Ur2, Sr2, Vr2 = U2[:, :r], S2[:r], Vh2[:r].conj().T
    Ab = Ur2.conj().T @ X1 @ Vr2 @ np.diag(1 / Sr2)

    # A = (Af Ab^{-1})^{1/2}
    M = Af @ np.linalg.inv(Ab)
    w, V = np.linalg.eig(M)
    lam = np.sqrt(w)
    # 从正向算子取值分支，保证频率符号与 Af 一致
    lam_f = np.linalg.eigvals(Af)
    for i in range(len(lam)):
        # 选与最近正向本征值同相位的根
        d1 = np.abs(lam[i] - lam_f).min()
        d2 = np.abs(-lam[i] - lam_f).min()
        if d2 < d1:
            lam[i] = -lam[i]
    # 模态：用 Af 的模态（结构更稳）
    wf, Wf = np.linalg.eig(Af)
    Phi = X2 @ Vr @ np.diag(1 / Sr) @ Wf
    # 频率对齐：把 fb 的 λ 按频率匹配到 Af 的列
    freq_f = np.angle(wf) / (2 * np.pi)
    freq_b = np.angle(lam) / (2 * np.pi)
    order = []
    used = set()
    for i in range(len(lam)):
        j = np.argmin(np.abs(freq_f - freq_b[i]) + np.abs(np.abs(wf) - np.abs(lam[i])))
        if j in used:
            j = np.argmin(np.abs(freq_f - freq_b[i]))
        order.append(j); used.add(j)
    lam_fb = np.abs(lam) * np.exp(1j * np.angle(wf[order]))
    return lam_fb, Phi[:, order], wf


def reconstruct(Phi, lam, b, T):
    k = np.arange(T)
    return Phi @ (lam[:, None] ** k[None, :] * b[:, None])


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

    lam_fb, Phi, lam_f = dmd_fb(X[:, 0:sp - 1], X[:, 1:sp], min(args.rank, sp - 1))
    print("rank=%d  训练 %d 帧" % (Phi.shape[1], sp))
    print("|λ| 中位数：正向 %.4f  →  fb-DMD %.4f"
          % (np.median(np.abs(lam_f)), np.median(np.abs(lam_fb))))

    freq = np.angle(lam_fb) / (2 * np.pi * dt)
    near = np.abs(np.abs(freq) - F_M2) < args.band
    print("M2 频段模态 %d 个，|λ| 范围 %.4f–%.4f"
          % (near.sum(), np.abs(lam_fb[near]).min(), np.abs(lam_fb[near]).max()))

    # 60 步放大倍率预估
    print("60 步放大：正向 %.2f 倍  →  fb %.2f 倍"
          % (np.abs(np.median(np.abs(lam_f))) ** 60, np.abs(np.median(np.abs(lam_fb[near]))) ** 60))

    Phin, lmn = Phi[:, near], lam_fb[near]
    b0 = np.linalg.lstsq(Phi, X[:, 0], rcond=None)[0]
    Xfree = reconstruct(Phin, lmn, b0[near], T)

    # 无真值标定方案：只用观测窗（前 sp 帧）的能量比
    Xtr = X[:, :sp]
    Xp_tr = Xfree[:, :sp]
    sc_energy = np.sqrt((Xtr ** 2).sum() / (Xp_tr ** 2).sum())
    print("\n无真值标定（训练窗能量匹配）系数 %.2f" % sc_energy)

    keep = x >= args.skip

    def score(pred, i0, i1):
        tu = t[i0:i1]
        A = m2_amp(u[i0:i1], tu)[keep]
        B = m2_amp(pred.T.reshape(T, nx, nz).real[i0:i1], tu)[keep]
        rr = np.corrcoef(A.ravel(), B.ravel())[0, 1]
        sc_true = (A * B).sum() / (B ** 2).sum()
        rm_true = np.sqrt(((A - B * sc_true) ** 2).mean())
        rm_auto = np.sqrt(((A - B * sc_energy) ** 2).mean())
        return rr, rm_true, rm_auto, B.mean() / A.mean(), sc_true

    print("\n%-10s %-8s %7s %9s %10s %8s" % ("模式", "区段", "相关", "重标RMSE", "自动标RMSE", "均值比"))
    for seg, (i0, i1) in [("训练段", (0, sp)), ("检验段", (sp, T))]:
        rr, rm, rma, mr, st = score(Xfree, i0, i1)
        print("%-10s %-8s %7.3f %9.4f %10.4f %8.2f" % ("fb-free", seg, rr, rm, rma, mr))

    # reproj 模式（用 fb 算子）
    Xrep = np.zeros_like(Xfree)
    pinv = np.linalg.pinv(Phin)
    for i in range(T):
        bi = pinv @ X[:, i]
        Xrep[:, i] = Phin @ (lmn ** 0 * bi)
    print("\n%-10s %-8s %7s %9s %10s %8s" % ("模式", "区段", "相关", "重标RMSE", "自动标RMSE", "均值比"))
    for seg, (i0, i1) in [("训练段", (0, sp)), ("检验段", (sp, T))]:
        rr, rm, rma, mr, st = score(Xrep, i0, i1)
        print("%-10s %-8s %7.3f %9.4f %10.4f %8.2f" % ("fb-reproj", seg, rr, rm, rma, mr))

    # 对比图
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    ax[0].scatter(np.abs(lam_f), freq, s=14, c="gray", alpha=.6, label="正向 DMD")
    ax[0].scatter(np.abs(lam_fb), np.angle(lam_fb) / (2 * np.pi * dt), s=16, c="b", alpha=.8, label="fb-DMD")
    ax[0].axvline(1.0, color="r", ls="--", lw=1.2)
    ax[0].axhline(F_M2, color="r", ls=":", lw=1)
    ax[0].set_xlabel("|λ|"); ax[0].set_ylabel("频率 (cpd)")
    ax[0].set_title("|λ| 修正对比"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)

    iz = nz // 2
    ax[1].plot(t, u[:, :, iz].mean(1), "k-", lw=2, label="SCHISM")
    ax[1].plot(t, Xfree.T.reshape(T, nx, nz).real[:, :, iz].mean(1), "b--", lw=1.5, label="fb-free")
    ax[1].plot(t, Xrep.T.reshape(T, nx, nz).real[:, :, iz].mean(1), "g-.", lw=1.5, label="fb-reproj")
    ax[1].axvline(t[sp], color="r", ls=":", lw=1.5)
    ax[1].set_xlabel("时间 (天)"); ax[1].set_ylabel("中层断面平均 u (m/s)")
    ax[1].set_title("fb-DMD 时序"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)

    At = m2_amp(u[sp:], t[sp:])[keep]
    for pred, c_, lab in [(Xfree, "b", "fb-free"), (Xrep, "g", "fb-reproj")]:
        B = m2_amp(pred.T.reshape(T, nx, nz).real[sp:], t[sp:])[keep]
        rr = np.corrcoef(At.ravel(), B.ravel())[0, 1]
        ax[2].scatter(At.ravel(), B.ravel(), s=5, alpha=.3, c=c_, label="%s r=%.3f" % (lab, rr))
    lim = [0, At.max() * 1.05]
    ax[2].plot(lim, lim, "k--", lw=1.2); ax[2].set_xlim(lim); ax[2].set_ylim(lim)
    ax[2].set_xlabel("SCHISM M2 (m/s)"); ax[2].set_ylabel("骨架 M2 (m/s)")
    ax[2].set_title("检验段散点"); ax[2].legend(fontsize=9); ax[2].grid(alpha=.3)

    plt.tight_layout()
    o = os.path.join(PROJ, "results", "tja1_dmd_fbdmd.png")
    plt.savefig(o, dpi=140, bbox_inches="tight")
    print("\n已写", o)


if __name__ == "__main__":
    main()
