# -*- coding: utf-8 -*-
"""156_dmd_tja1.py —— 用 DMD 从 SCHISM 数据估线性 M2 骨架，与 CELT 对比。

动机
----
CELT 是解析的线性 M2 解，在 TJA1 上与 SCHISM 空间相关只有 0.073、形状相反
（CELT 单调衰减，SCHISM 沿断面平坦）。失败原因是线性无耗散假设，不是参数。

那么换成「同样线性、但参数从数据估」的算子会怎样？这就是 DMD：
X_{t+1} ≈ A X_t，A 的谱分解给出模态 Φ 与本征值 λ（频率 + 增长率）。

口径
----
* 只保留 M2 频段（|f - 1.9324 cpd| < 0.3）的模态，用它们重建时间序列
* 对重建结果做 M2 谐波拟合，得到振幅场 —— 这是「DMD 估的 M2 线性骨架」
* 与 SCHISM 真值的 M2 振幅对比，屏蔽深端 30 km 边界强迫区
* 与 CELT 用同一套评估，三者并列

用法：156_dmd_tja1.py [--rank 120] [--skip 30] [--band 0.3]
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
F_M2 = 1.0 / (12.42 / 24.0)          # cpd


def m2_amp(u, t):
    om = 2 * np.pi / (12.42 / 24)
    X = np.stack([np.cos(om * t), np.sin(om * t)], 1)
    B = np.linalg.lstsq(X, u.reshape(len(t), -1), rcond=None)[0]
    return np.hypot(B[0], B[1]).reshape(u.shape[1], u.shape[2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=120)
    ap.add_argument("--skip", type=float, default=30.0)
    ap.add_argument("--band", type=float, default=0.3, help="M2 频段半宽 cpd")
    args = ap.parse_args()

    s = np.load(os.path.join(PROJ, "data", "ml", "schism_2dv_tja1.npz"))
    u, t, x, H = s["u"], s["t"], s["x_km"], s["H"]
    T, nx, nz = u.shape
    dt = t[1] - t[0]
    print("数据 %d 帧 × %d 点 × %d 层，dt=%.4f 天" % (T, nx, nz, dt))

    X = u.reshape(T, -1).T.astype("f8")          # (N, T)
    X1, X2 = X[:, :-1], X[:, 1:]

    U, S, Vh = np.linalg.svd(X1, full_matrices=False)
    r = min(args.rank, len(S))
    Ur, Sr = U[:, :r], S[:r]
    Vr = Vh[:r].conj().T
    print("SVD 完成，rank=%d，能量占比 %.6f" % (r, (Sr ** 2).sum() / (S ** 2).sum()))

    Atil = Ur.conj().T @ X2 @ Vr @ np.diag(1.0 / Sr)
    lam, W = np.linalg.eig(Atil)
    Phi = X2 @ Vr @ np.diag(1.0 / Sr) @ W          # (N, r)
    freq = np.angle(lam) / (2 * np.pi * dt)        # cpd
    growth = np.abs(lam)                            # 每步模长，=1 表示中性

    print("\n本征值统计：|λ| 中位数 %.4f，最大 %.4f" % (np.median(growth), growth.max()))
    near = np.abs(np.abs(freq) - F_M2) < args.band
    print("落在 M2 频段(%.2f±%.2f cpd)的模态 %d 个" % (F_M2, args.band, near.sum()))
    for i in np.where(near)[0][:8]:
        print("   λ%d  f=%+.3f cpd  |λ|=%.4f  相对 M2 偏差 %+.3f cpd"
              % (i, freq[i], growth[i], abs(freq[i]) - F_M2))

    # 用 M2 频段模态重建
    b = np.linalg.lstsq(Phi, X[:, 0], rcond=None)[0]
    k = np.arange(T)
    power = lam[:, None] ** k[None, :]
    Xrec_m2 = Phi[:, near] @ (power[near] * b[near, None])
    Xrec_all = Phi @ (power * b[:, None])

    amp_true = m2_amp(u, t)
    amp_dmd = m2_amp(Xrec_m2.T.reshape(T, nx, nz).real, t)

    # CELT
    from scipy.interpolate import interp1d
    c = np.load(os.path.join(PROJ, "data", "celt_py_tja1.npz"))
    amp_c_raw = np.abs(c["u"])
    amp_c = np.zeros_like(amp_true)
    zn_c = np.linspace(0, 1, amp_c_raw.shape[1])
    z = s["z"]
    for i in range(nx):
        zn_s = z[:, i, :].mean(0) / H[i]
        amp_c[i] = interp1d(zn_c, amp_c_raw[i], bounds_error=False,
                            fill_value=(amp_c_raw[i, 0], amp_c_raw[i, -1]))(zn_s)

    keep = x >= args.skip
    xs = x[keep]

    def score(pred):
        A, B = amp_true[keep], pred[keep]
        rr = np.corrcoef(A.ravel(), B.ravel())[0, 1]
        rm = np.sqrt(((A - B) ** 2).mean())
        return rr, rm, B.mean() / A.mean()

    # 幅值重标定：用最小二乘把骨架整体缩放到真值尺度，检验"只剩结构误差"时能到多少
    sc = (amp_true[keep] * amp_dmd[keep]).sum() / (amp_dmd[keep] ** 2).sum()
    amp_dmd_sc = amp_dmd * sc
    print("\nDMD-M2 幅值重标定系数 %.2f（骨架偏小 %.1f 倍）" % (sc, 1 / sc))

    print("\n%-16s %8s %8s %8s" % ("方案", "空间相关", "RMSE", "均值比"))
    rows = []
    for name, pred in [("CELT 解析", amp_c), ("DMD-M2", amp_dmd),
                       ("DMD-M2(重标定)", amp_dmd_sc)]:
        rr, rm, mr = score(pred)
        rows.append((name, rr, rm, mr))
        print("%-12s %8.3f %8.3f %8.2f" % (name, rr, rm, mr))

    # 重建误差（全频段）
    err_all = np.linalg.norm(X - Xrec_all.real) / np.linalg.norm(X)
    err_m2 = np.linalg.norm(X - Xrec_m2.real) / np.linalg.norm(X)
    print("\nDMD 重建相对误差：全模态 %.3f，仅 M2 频段 %.3f" % (err_all, err_m2))

    # M2 模态的空间振幅
    idx_m2 = np.where(near)[0]
    phi_mag = np.abs(Phi[:, idx_m2] * b[idx_m2]).sum(1).reshape(nx, nz)

    # ---- 图 ----
    fig = plt.figure(figsize=(21, 9))
    gs = fig.add_gridspec(2, 4, hspace=.32, wspace=.26)
    zn = np.linspace(0, 1, nz)

    ax = fig.add_subplot(gs[0, 0])
    ax.plot(x, H, "k-"); ax.invert_yaxis()
    ax.axvspan(0, args.skip, color="gray", alpha=.25)
    ax.set_xlabel("x (km)"); ax.set_ylabel("H (m)"); ax.set_title("TJA1 地形")

    for j, (title, arr) in enumerate([("SCHISM 真值", amp_true), ("DMD-M2 骨架", amp_dmd),
                                     ("CELT 解析", amp_c)]):
        ax = fig.add_subplot(gs[0, j + 1])
        p = ax.pcolormesh(x, zn, arr.T, shading="auto", cmap="viridis",
                          vmin=0, vmax=max(amp_true.max(), amp_dmd.max(), amp_c.max()))
        ax.invert_yaxis(); ax.set_xlabel("x (km)"); ax.set_ylabel("z/H")
        ax.set_title(title); plt.colorbar(p, ax=ax, label="m/s")

    ax = fig.add_subplot(gs[1, 0:2])
    for iz, lab in [(0, "底层"), (nz // 2, "中层"), (nz - 1, "表层")]:
        ax.plot(x, amp_true[:, iz], "k-", lw=1.6, alpha=.8)
        ax.plot(x, amp_dmd[:, iz], "b--", lw=1.3)
        ax.plot(x, amp_c[:, iz], "r:", lw=1.3)
    ax.axvspan(0, args.skip, color="gray", alpha=.25)
    ax.plot([], [], "k-", label="SCHISM"); ax.plot([], [], "b--", label="DMD-M2")
    ax.plot([], [], "r:", label="CELT")
    ax.set_xlabel("x (km)"); ax.set_ylabel("M2 振幅 (m/s)")
    ax.set_title("沿断面振幅（底/中/表）"); ax.legend(fontsize=8); ax.grid(alpha=.3)

    ax = fig.add_subplot(gs[1, 2])
    A = amp_true[keep]
    for pred, c_, lab in [(amp_dmd, "b", "DMD-M2"), (amp_dmd_sc, "g", "DMD-M2 重标定"),
                          (amp_c, "r", "CELT")]:
        B = pred[keep]
        rr = np.corrcoef(A.ravel(), B.ravel())[0, 1]
        ax.scatter(A.ravel(), B.ravel(), s=5, alpha=.3, c=c_, label="%s r=%.3f" % (lab, rr))
    lim = [0, A.max() * 1.05]
    ax.plot(lim, lim, "k--", lw=1.2)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("SCHISM M2 (m/s)"); ax.set_ylabel("骨架 M2 (m/s)")
    ax.set_title("点对点散点"); ax.legend(fontsize=9); ax.grid(alpha=.3)

    ax = fig.add_subplot(gs[1, 3])
    ax.scatter(growth, freq, s=14, c="gray", alpha=.6)
    m = near
    ax.scatter(growth[m], freq[m], s=40, c="b", marker="*", label="M2 频段")
    ax.axhline(F_M2, color="r", ls="--", lw=1, label="M2 = %.3f cpd" % F_M2)
    ax.axhline(-F_M2, color="r", ls="--", lw=1)
    ax.set_xlabel("|λ|（每步模长，1=中性）"); ax.set_ylabel("频率 (cpd)")
    ax.set_title("DMD 谱"); ax.legend(fontsize=9); ax.grid(alpha=.3)

    out = os.path.join(PROJ, "results", "tja1_dmd_vs_celt.png")
    plt.savefig(out, dpi=140, bbox_inches="tight")
    print("\n已写", out)


if __name__ == "__main__":
    main()
