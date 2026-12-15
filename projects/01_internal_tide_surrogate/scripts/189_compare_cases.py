# -*- coding: utf-8 -*-
"""189_compare_cases.py —— Buoy1 位置四个算例的内潮对比总结图。

对比对象：
  msacs2  135° 单坡断面，7.5 天，深端 eta 常数 0.1
  l15     同上但 15 天
  e0      同上但深端 eta 改为 0（干净边界）
  tja1    多陡坎断面（项目一直用的主算例），7.5 天

四幅面板：
  (a) Buoy1(x=153) 斜压 M2 垂向剖面 + 实测 0.020–0.038 带
  (b) 断面斜压 M2 的中位与最大（柱状，对数纵轴）
  (c) 断面 M2 水位振幅的中位与最大（判断正压潮是否建立起来）
  (d) Buoy1 时均 u 剖面（看低频流被 eta 台阶放大到什么程度）

用法：MPLCONFIGDIR=/tmp/mplfix python 189_compare_cases.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
RES = os.path.join(PROJ, "results"); ML = os.path.join(PROJ, "data", "ml")
for cand in ["/System/Library/Fonts/Supplemental/Arial Unicode.ttf"]:
    if os.path.exists(cand):
        font_manager.fontManager.addfont(cand)
plt.rcParams["font.family"] = ["Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

M2 = 1.9324
CASES = [("msacs2", "msacs2 7.5d\neta台阶0.1", "#2b6ea8"),
         ("l15", "l15 15d\neta台阶0.1", "#1f9d55"),
         ("e0", "e0 7.5d\neta=0", "#c0392b"),
         ("tja1", "tja1 7.5d\n(多陡坎对照)", "#8e44ad")]

NPZ = {"msacs2": "schism_2dv_msacs2.npz", "l15": "schism_2dv_msacs2_l15.npz",
       "e0": "schism_2dv_msacs2_e0.npz", "tja1": "schism_2dv_tja1.npz"}
M2BC = {"msacs2": "msacs2_m2bc.npz", "l15": "msacs2_l15_m2bc.npz",
        "e0": "msacs2_e0_m2bc.npz", "tja1": "tja1_m2bc.npz"}


def elev_m2_amp(el, t, margin=32, win=32):
    """逐 x 求 M2 水位振幅（48 h 高通 + {cos,sin,常数}）。"""
    out = np.empty(el.shape[1])
    ker = np.ones(win) / win
    idx = np.arange(el.shape[0])
    m = (idx >= margin) & (idx <= el.shape[0] - 1 - margin)
    w = 2 * np.pi * M2 * t / 24.0
    D = np.stack([np.cos(w)[m], np.sin(w)[m], np.ones(m.sum())], 1)
    for i in range(el.shape[1]):
        y = el[:, i] - np.convolve(el[:, i], ker, "same")
        c = np.linalg.lstsq(D, y[m], rcond=None)[0]
        out[i] = np.hypot(c[0], c[1])
    return out


def main():
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 8.5))
    rec = {}

    # ---- (a) Buoy1 斜压 M2 剖面 ----
    a = ax[0, 0]
    for tag, lab, col in CASES:
        d = np.load(os.path.join(ML, M2BC[tag]))
        A2p, k, H = d["A2p"], int(d["i_b1"]), d["H"]
        z = np.load(os.path.join(ML, NPZ[tag]))["z"][0, k]     # 首帧的层深
        a.plot(A2p[k], z, lw=2, color=col, label=lab.replace("\n", " "))
        rec[tag] = dict(H=H[k], mid=A2p[k][np.argmin(np.abs(z - 0.4 * H[k]))],
                        mx=A2p[k].max(), sec=np.median(d["A2p"]))
    a.axvspan(0.020, 0.038, color="orange", alpha=0.25, label="实测 Buoy1 0.020–0.038")
    a.set_xlabel("斜压 M2 振幅 (m/s)"); a.set_ylabel("深度 (m)")
    a.set_xscale("log"); a.set_xlim(5e-5, 5e-2)
    a.set_title("(a) Buoy1 位置(x=153 km, H≈1625 m) 斜压 M2 剖面", fontsize=10)
    a.legend(fontsize=6.8); a.grid(alpha=0.3, which="both")

    # ---- (b) 断面斜压 M2 中位/最大 ----
    b = ax[0, 1]
    xs = np.arange(len(CASES)); labels = [c[1] for c in CASES]
    med = [rec[t]["sec"] for t, _, _ in CASES]
    mx = [np.load(os.path.join(ML, M2BC[t]))["A2p"].max() for t, _, _ in CASES]
    b.bar(xs - 0.18, med, 0.36, label="断面中位", color="#7f8c8d")
    b.bar(xs + 0.18, mx, 0.36, label="断面最大", color="#2b6ea8")
    b.set_yscale("log"); b.set_xticks(xs)
    b.set_xticklabels(labels, fontsize=6.5)
    b.set_ylabel("斜压 M2 (m/s)")
    b.set_title("(b) 断面斜压 M2：中位与最大", fontsize=10)
    b.legend(fontsize=8); b.grid(alpha=0.3, axis="y", which="both")

    # ---- (c) 断面 M2 水位振幅 ----
    c = ax[1, 0]
    emed, emax = [], []
    for tag, _, _ in CASES:
        d = np.load(os.path.join(ML, NPZ[tag]))
        amp = elev_m2_amp(d["elev"].astype("f8"), d["t"])
        emed.append(np.median(amp)); emax.append(amp.max())
    c.bar(xs - 0.18, emed, 0.36, color="#7f8c8d", label="断面中位")
    c.bar(xs + 0.18, emax, 0.36, color="#c0392b", label="断面最大")
    c.axhspan(0.2, 0.4, color="orange", alpha=0.18, label="该海域 M2 水位常见量级 0.2–0.4 m")
    c.set_yscale("log"); c.set_xticks(xs); c.set_xticklabels(labels, fontsize=6.5)
    c.set_ylabel("M2 水位振幅 (m)")
    c.set_title("(c) 断面内 M2 水位振幅：正压潮有没有建立起来", fontsize=10)
    c.legend(fontsize=7.5); c.grid(alpha=0.3, axis="y", which="both")

    # ---- (d) Buoy1 时均 u 剖面 ----
    dd = ax[1, 1]
    for tag, lab, col in CASES:
        d = np.load(os.path.join(ML, NPZ[tag]))
        u, z, k = d["u"].astype("f8"), d["z"][0], int(np.load(os.path.join(ML, M2BC[tag]))["i_b1"])
        dd.plot(u[:, k, :].mean(0), z[k], lw=2, color=col, label=lab.replace("\n", " "))
    dd.axvline(0, color="k", lw=0.8)
    dd.set_xlabel("时均 u (m/s)"); dd.set_ylabel("深度 (m)")
    dd.set_title("(d) Buoy1 时均流剖面（eta 台阶的副作用）", fontsize=10)
    dd.legend(fontsize=6.8); dd.grid(alpha=0.3)

    fig.suptitle("Buoy1 内潮复现能力对比：单坡断面 vs 多陡坎断面，以及 eta 台阶的影响", fontsize=11)
    plt.tight_layout()
    out = os.path.join(RES, "compare_cases_buoy1.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print("已写", out)
    print("\n%-8s %-28s %-10s %-10s %-10s %-10s" % ("case", "Buoy1:H", "中层斜压", "剖面max", "断面中位", "断面水位中位"))
    for i, (tag, _, _) in enumerate(CASES):
        print("%-8s H=%-6.0f 中层斜压 %.4f 剖面max %.4f 断面中位 %.4f 水位中位 %.4f"
              % (tag, rec[tag]["H"], rec[tag]["mid"], rec[tag]["mx"], rec[tag]["sec"], emed[i]))


if __name__ == "__main__":
    main()
