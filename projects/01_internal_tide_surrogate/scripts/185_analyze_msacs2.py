# -*- coding: utf-8 -*-
"""185_analyze_msacs2.py —— 116°E 断面（穿 Buoy1）M2 场分析。

回答两个问题：
1. 这条断面的内潮到底多强（M2 振幅 x-z 分布）
2. Buoy1 位置（x≈75 km，H=1612 m）的模式 M2 是否落在实测 0.020–0.038 m/s 区间

同时给出 M4/M2 比，与实测 0.21 对照。

用法：MPLCONFIGDIR=/tmp/mplfix python 185_analyze_msacs2.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
RES = os.path.join(PROJ, "results")
for cand in ["/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
             "/System/Library/Fonts/Hiragino Sans GB.ttc"]:
    if os.path.exists(cand):
        font_manager.fontManager.addfont(cand)
plt.rcParams["font.family"] = ["Arial Unicode MS", "Heiti SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

M2 = 1.9324   # cpd
M4 = 3.8648


def fit_amp(u, t_h, freq):
    """逐 (x,z) 最小二乘拟合 A cos(2π f t) + B sin(...)，返回振幅 sqrt(A²+B²)。"""
    w = 2 * np.pi * freq * t_h / 24.0
    C, S = np.cos(w), np.sin(w)
    # 去掉前 1 天（spin-up）
    m = t_h / 24.0 >= 1.0
    uu = u[m]
    Cm, Sm = C[m], S[m]
    n = len(Cm)
    # 法方程 2×2，逐 (x,z)
    cc = (Cm ** 2).sum(); ss = (Sm ** 2).sum(); cs = (Cm * Sm).sum()
    uc = (uu * Cm[:, None, None]).sum(0)
    us = (uu * Sm[:, None, None]).sum(0)
    det = cc * ss - cs ** 2
    A = (uc * ss - us * cs) / det
    B = (us * cc - uc * cs) / det
    return np.sqrt(A ** 2 + B ** 2)


def main():
    d = np.load(os.path.join(PROJ, "data", "ml", "schism_2dv_msacs2.npz"))
    u, t, xk, H = d["u"], d["t"] * 24, d["x_km"], d["H"]
    nx, nz = u.shape[1], u.shape[2]
    print("u", u.shape, "  |u|max %.4f m/s" % np.abs(u).max())

    A2 = fit_amp(u, t, M2)
    A4 = fit_amp(u, t, M4)

    # 中层（40% 深度）沿断面
    zmid = np.array([np.interp(0.4 * H[i], np.linspace(0, H[i], nz), np.arange(nz)) for i in range(nx)])
    i_b1 = np.argmin(np.abs(xk - 153.0))
    print("\nBuoy1 位置 x=%.0f km  H=%.0f m" % (xk[i_b1], H[i_b1]))
    print("  中层 M2 振幅 %.4f m/s   M4/M2 %.2f" % (A2[i_b1, int(zmid[i_b1])],
                                                  A4[i_b1, int(zmid[i_b1])] / max(A2[i_b1, int(zmid[i_b1])], 1e-9)))
    print("  M2 沿深度：最大 %.4f（层 %d）→ 表 %.4f" % (A2[i_b1].max(), A2[i_b1].argmax(), A2[i_b1, -1]))
    # 断面整体
    print("\n断面 M2：min %.4f  max %.4f  median %.4f" % (A2.min(), A2.max(), np.median(A2)))
    print("M4/M2（中层均值）：%.2f" % np.nanmedian(A4 / np.maximum(A2, 1e-9)))

    # ---- 画图 ----
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    # (a) x-z M2
    a = ax[0, 0]
    im = a.pcolormesh(xk, np.linspace(0, 1, nz), A2.T, shading="auto", cmap="viridis")
    a.plot(xk, H[::-1] / H.max() * 0 + 1, alpha=0)   # 占位
    a.axvline(xk[i_b1], color="r", ls="--", lw=1)
    a.text(xk[i_b1] + 3, 0.9, "Buoy1", color="r", fontsize=9)
    a.set_xlabel("x (km)"); a.set_ylabel("σ = z/H")
    a.set_title("(a) M2 振幅场 (m/s)", fontsize=10)
    plt.colorbar(im, ax=a, shrink=0.8)

    # (b) 沿断面中层振幅
    b = ax[0, 1]
    b.plot(xk, [A2[i, int(zmid[i])] for i in range(nx)], lw=2, color="#2b6ea8")
    b.axvline(xk[i_b1], color="r", ls="--", lw=1)
    b.axhspan(0.020, 0.038, color="orange", alpha=0.25)
    b.text(5, 0.033, "实测 Buoy1 0.020–0.038", fontsize=8, color="#b06a00")
    b.set_xlabel("x (km)"); b.set_ylabel("中层 M2 振幅 (m/s)")
    b.set_title("(b) 中层 M2 沿断面", fontsize=10); b.grid(alpha=0.3)

    # (c) Buoy1 位置垂向剖面
    c = ax[1, 0]
    dep = np.linspace(0, H[i_b1], nz) / 1000
    c.plot(A2[i_b1], dep, lw=2, color="#2b6ea8", label="模式 M2")
    c.axvspan(0.020, 0.038, color="orange", alpha=0.25, label="实测区间")
    c.set_xlabel("M2 振幅 (m/s)"); c.set_ylabel("深度 (km)")
    c.invert_yaxis(); c.legend(fontsize=8)
    c.set_title("(c) Buoy1 位置垂向剖面", fontsize=10); c.grid(alpha=0.3)

    # (d) 中层时序（Buoy1）
    dd = ax[1, 1]
    dd.plot(t, u[:, i_b1, int(zmid[i_b1])], lw=1.4, color="#444")
    dd.set_xlabel("时间 (h)"); dd.set_ylabel("u (m/s)")
    dd.set_title("(d) Buoy1 中层 u 时序（含 spin-up）", fontsize=10); dd.grid(alpha=0.3)

    plt.tight_layout()
    out = os.path.join(RES, "msacs2_m2.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print("\n已写", out)
    np.savez(os.path.join(PROJ, "data", "ml", "msacs2_m2.npz"),
             A2=A2, A4=A4, x_km=xk, H=H, i_b1=i_b1)


if __name__ == "__main__":
    main()
