# -*- coding: utf-8 -*-
"""155_tja1_celt_vs_schism.py —— TJA1 断面上 CELT 线性解与 SCHISM 的对比。

口径：
  * SCHISM 取 M2 谐波振幅（对 120 帧逐点拟合 cos/sin），屏蔽深端边界强迫区
  * CELT 是稳态单频解，直接取 |u| 作为 M2 振幅
  * 两者按 z/H 归一化深度插值到同一网格
  * 输出：分段振幅比值、空间相关、x-z 双面板、分段柱状

用法：155_tja1_celt_vs_schism.py [--skip 30]
"""
import argparse, os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
for _p in ['/System/Library/Fonts/PingFang.ttc']:
    try: _fm.fontManager.addfont(_p)
    except Exception: pass
plt.rcParams['font.sans-serif']=['PingFang SC','Arial Unicode MS','DejaVu Sans']
plt.rcParams['axes.unicode_minus']=False
from scipy.interpolate import interp1d

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)


def m2_amp(u, t):
    """对时间维拟合 M2。u:(T,nx,nz) -> amp:(nx,nz)"""
    om = 2 * np.pi / (12.42 / 24)
    X = np.stack([np.cos(om * t), np.sin(om * t)], 1)
    B = np.linalg.lstsq(X, u.reshape(len(t), -1), rcond=None)[0]
    return np.hypot(B[0], B[1]).reshape(u.shape[1], u.shape[2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", type=float, default=30.0, help="屏蔽深端边界强迫区宽度 km")
    args = ap.parse_args()

    s = np.load(os.path.join(PROJ, "data", "ml", "schism_2dv_tja1.npz"))
    c = np.load(os.path.join(PROJ, "data", "celt_py_tja1.npz"))
    u, z, H, x = s["u"], s["z"], s["H"], s["x_km"]
    t = s["t"]

    amp_s = m2_amp(u, t)                      # (nx, nz)
    amp_c_raw = np.abs(c["u"])                # (nx, 400)  0=底 -1=表

    # CELT 按 z/H 插值到 SCHISM 的层
    nx, nz = amp_s.shape
    amp_c = np.zeros_like(amp_s)
    zn_c = np.linspace(0, 1, amp_c_raw.shape[1])
    for i in range(nx):
        zn_s = z[:, i, :].mean(0) / H[i]       # SCHISM 层相对高度
        amp_c[i] = interp1d(zn_c, amp_c_raw[i], bounds_error=False,
                            fill_value=(amp_c_raw[i, 0], amp_c_raw[i, -1]))(zn_s)

    keep = x >= args.skip
    A, B = amp_s[keep], amp_c[keep]
    xs = x[keep]

    # 分段比值（按 x 分 4 段）
    edges = np.linspace(args.skip, x[-1], 5)
    print("屏蔽 %0.0f km 内边界强迫区，参与 %d 列\n" % (args.skip, keep.sum()))
    print("%-16s %8s %8s %8s" % ("区间 km", "SCHISM", "CELT", "比值"))
    ratios = []
    for k in range(4):
        m = (xs >= edges[k]) & (xs < edges[k + 1])
        a, b = A[m].mean(), B[m].mean()
        ratios.append(b / a)
        print("%-16s %8.3f %8.3f %8.2f" % ("%.0f–%.0f" % (edges[k], edges[k + 1]), a, b, b / a))

    r = np.corrcoef(A.ravel(), B.ravel())[0, 1]
    rmse = np.sqrt(((A - B) ** 2).mean())
    print("\n空间相关 r = %.3f   RMSE = %.3f m/s" % (r, rmse))
    print("全局均值比 = %.2f" % (B.mean() / A.mean()))

    # 图
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.32, wspace=0.28)
    zn = np.linspace(0, 1, nz)

    ax = fig.add_subplot(gs[0, 0])
    ax.plot(x, H, "k-"); ax.invert_yaxis()
    ax.axvspan(0, args.skip, color="gray", alpha=.25)
    ax.set_xlabel("x (km)"); ax.set_ylabel("H (m)"); ax.set_title("TJA1 topography")

    ax = fig.add_subplot(gs[0, 1])
    p = ax.pcolormesh(x, zn, amp_s.T, shading="auto", cmap="viridis")
    ax.invert_yaxis(); ax.set_xlabel("x (km)"); ax.set_ylabel("z/H")
    ax.set_title("SCHISM M2 amplitude"); plt.colorbar(p, ax=ax, label="m/s")

    ax = fig.add_subplot(gs[0, 2])
    p = ax.pcolormesh(x, zn, amp_c.T, shading="auto", cmap="viridis")
    ax.invert_yaxis(); ax.set_xlabel("x (km)"); ax.set_ylabel("z/H")
    ax.set_title("CELT M2 amplitude"); plt.colorbar(p, ax=ax, label="m/s")

    ax = fig.add_subplot(gs[1, 0])
    cols = ["C0", "C1", "C2", "C3"]
    ax.bar(range(4), ratios, color=cols, alpha=.85, width=.6)
    for k in range(4):
        ax.text(k, ratios[k] + .05, "%.2f" % ratios[k], ha="center", fontsize=10)
    ax.axhline(1, color="k", ls="--", lw=1)
    ax.set_xticks(range(4)); ax.set_xticklabels(["%.0f–%.0f" % (edges[k], edges[k + 1]) for k in range(4)])
    ax.set_ylabel("CELT / SCHISM"); ax.set_title("分段振幅比值"); ax.grid(alpha=.3)

    ax = fig.add_subplot(gs[1, 1])
    ax.scatter(A.ravel(), B.ravel(), s=4, alpha=.35)
    lim = [0, max(A.max(), B.max()) * 1.05]
    ax.plot(lim, lim, "r--", lw=1.2)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("SCHISM M2 (m/s)"); ax.set_ylabel("CELT M2 (m/s)")
    ax.set_title("点对点散点  r=%.3f" % r); ax.grid(alpha=.3)

    ax = fig.add_subplot(gs[1, 2])
    for iz, lab in [(0, "bottom"), (nz // 2, "mid"), (nz - 1, "surface")]:
        ax.plot(x, amp_s[:, iz], "k-", lw=1.4, alpha=.75)
        ax.plot(x, amp_c[:, iz], "r--", lw=1.4, label=None if iz else "SCHISM 实线 / CELT 虚线")
    ax.axvspan(0, args.skip, color="gray", alpha=.25)
    ax.set_xlabel("x (km)"); ax.set_ylabel("M2 amplitude (m/s)")
    ax.set_title("沿断面振幅（底/中/表）"); ax.legend(fontsize=8); ax.grid(alpha=.3)

    out = os.path.join(PROJ, "results", "tja1_celt_vs_schism.png")
    plt.savefig(out, dpi=140, bbox_inches="tight")
    print("\n已写", out)


if __name__ == "__main__":
    main()
