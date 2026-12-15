"""Figure for the Python CELT + alpha(x) experiment (TJ-A1 section)."""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from celtpy import celt                              # noqa: E402

plt.rcParams["font.family"] = ["PingFang HK", "Songti SC", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

NPZ_PY = os.path.join(HERE, "synthetic", "physics", "pycelt_alpha_TJA1.npz")
JSON = os.path.join(HERE, "synthetic", "physics", "pycelt_alpha_TJA1.json")
NPZ_MAT = ("/Users/miaorunqiao/mrq/mrqq/haixing/Linear_Internal_Wave_model/"
           "new/验证/section_start116_20p5_pass_TJA1_250km_1024pts_results.npz")
OUT = os.path.join(HERE, "synthetic", "physics", "pycelt_alpha_TJA1.png")

OBS = (0.0122, 0.0163)
SCHISM = 0.0219
TJ_KM = 151.8
COL = {"S1_lossless": "#1f4e79", "S2_alpha_L381": "#c0392b",
       "S3_alpha_L381_x2": "#e67e22", "S0_nu1e-2": "#7f8c8d"}


def main():
    d = np.load(NPZ_PY)
    with open(JSON) as fh:
        rep = json.load(fh)
    x = d["x"] / 1e3
    z = d["z"]
    H = d["H"]
    c = d["c"]
    dm = np.load(NPZ_MAT)
    u_m = dm["u"]
    Hm = dm["H_profile"].astype(float).ravel()
    xm = dm["x_out"].ravel()

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.4))

    # ---------------- A: near-bottom amplitude along the section
    ax = axes[0, 0]
    for k, lab in (("S1_lossless", "无阻尼（nu=0）"),
                   ("S2_alpha_L381", "α(x)：L=381 km"),
                   ("S3_alpha_L381_x2", "α(x)：2×L=381 km")):
        ax.plot(x, d[f"{k}_nb"], lw=1.9, color=COL[k], label=lab)
    ax.axhspan(*OBS, color="#2ecc71", alpha=0.25, label="观测 ADCP（去正压）")
    ax.axhline(SCHISM, color="k", ls="--", lw=1.2, label="SCHISM 2DV")
    ax.axvline(TJ_KM, color="0.4", ls=":", lw=1.2)
    ax.annotate("TJ-A1", (TJ_KM, 0.004), xytext=(TJ_KM - 42, 0.006),
                fontsize=10, color="0.35")
    mb = np.array([np.interp(0.98 * Hm[j], z, np.abs(u_m[j]))
                   for j in range(xm.size)])
    ax.plot(xm / 1e3, mb * 0.45, color="0.6", lw=1.2, ls="-.",
            label="旧 MATLAB 解（按 B0 缩放）")
    ax.set_xlabel("离岸距离 x (km)")
    ax.set_ylabel("近底（0.98H）M2 |u| (m/s)")
    ax.set_title("(a) 近底流速沿程：阻尼方案对比", fontsize=12)
    ax.set_ylim(0, 0.13)
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25)

    # ---------------- B: vertical profile at TJ-A1
    ax = axes[0, 1]
    i_tj = int(np.argmin(np.abs(x - TJ_KM)))
    for k, lab in (("S1_lossless", "无阻尼"), ("S2_alpha_L381", "α：L=381 km"),
                   ("S3_alpha_L381_x2", "α：2×")):
        p = d[f"{k}_prof"]
        ax.plot(np.abs(p), z / H[i_tj], lw=1.9, color=COL[k], label=lab)
    ax.axvspan(*OBS, color="#2ecc71", alpha=0.25, label="观测区间")
    ax.set_xlabel("|u| (m/s)")
    ax.set_ylabel("z / H")
    ax.set_title("(b) TJ-A1 处垂向结构（H=%.0f m）" % H[i_tj], fontsize=12)
    ax.invert_yaxis()
    ax.set_ylim(1.0, 0.0)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    # ---------------- C: numerical check, net flux conservation
    ax = axes[1, 0]
    net_py = d["S1_lossless_net"]
    net_m = (0.5 * dm["c"] * (np.abs(dm["A"]) ** 2 - np.abs(dm["B"]) ** 2)
             * Hm[None, :]).sum(0)
    ax.plot(x, net_py / net_py[0], color="#1f4e79", lw=2.0,
            label="Python 推进法：漂移 %.1f%%" % rep["S1_lossless"]["net_drift_pct"])
    ax.plot(xm / 1e3, net_m / net_m[0], color="#c0392b", lw=2.0,
            label="MATLAB 全局解法：漂移 %.1f%%" % (30.6))
    ax.axhline(1.0, color="k", lw=0.8, ls=":")
    ax.set_xlabel("离岸距离 x (km)")
    ax.set_ylabel("净能量通量 / 首断面值")
    ax.set_title("(c) 数值可靠性：净通量守恒检验", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)

    # ---------------- D: alpha profiles
    ax = axes[1, 1]
    a1 = 1.0 / 381e3
    ax.semilogy(x, np.full_like(x, a1), "k--", lw=1.4,
                label="α₁ = 1/381 km = 2.6×10⁻⁶ m⁻¹")
    nsel = [1, 2, 3, 5, 8]
    for n in nsel:
        ax.semilogy(x, a1 * (c[1] / c[n]) ** 2, lw=1.2,
                    label=f"模式 {n}（∝ c₁²/cₙ²）")
    ax.set_xlabel("离岸距离 x (km)")
    ax.set_ylabel("αₙ (m⁻¹)")
    ax.set_title("(d) 由观测衰减尺度给出的阻尼剖面", fontsize=12)
    ax.legend(fontsize=7.5, ncol=2)
    ax.grid(alpha=0.25)

    fig.suptitle("CELT 的 Python 版：移植、数值修正与 α(x) 阻尼",
                 fontsize=15, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(OUT, dpi=170)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
