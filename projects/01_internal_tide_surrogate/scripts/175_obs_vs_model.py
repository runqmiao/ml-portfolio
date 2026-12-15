# -*- coding: utf-8 -*-
"""175_obs_vs_model.py —— 实测 ADCP 的 M2/M4 与 TJA1 模式对比。

三个对比量
----------
1. M2 振幅的垂向剖面（实测 vs 模式）
2. M4/M2 比（非线性强度）
3. M2 相位随深度的转向（模态结构判据）

必须守住的边界（写进图里，避免过度声称）
--------------------------------------
* 深度：ADCP 最深 848 m；TJA1 浅端水深 560 m，深端 2750 m。**只有浅端上部可比**
* 位置：Buoy1 距 TJA1 浅端约 92 km，不在断面上
* 时间：实测是 2014 年真实海洋，模式是理想 2DV 算例 → 只能比统计量，不能比逐帧

沿断面方向的确定
----------------
TJA1 从深端 (118.267E,19.769N) 到浅端 (116.0E,20.5N)。换算成 km：
dx=-237.1, dy=+81.1 → 方位角 atan2(dx,dy)=288.9°，
即"从深端指向浅端"为 108.9°。ADCP 的 direction 是流向（北起顺时针），
故 u_along = speed * cos(dir - 108.9°)。

与旧代码隔离：只新建脚本和新图，不改任何已有文件。
"""
import os, glob, argparse
import numpy as np
import xarray as xr
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
for _p in ['/System/Library/Fonts/PingFang.ttc']:
    try: _fm.fontManager.addfont(_p)
    except Exception: pass
plt.rcParams['font.sans-serif'] = ['PingFang SC', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
RAW = os.path.join(PROJ, "data", "real", "scs_public", "mooring_raw",
                   "Moored Observation in Northern South China Sea during 2014-2016", "2014-2015")
ADCP_DIR = os.path.join(RAW, "Ocean", "Current", "ADCP")
RES = os.path.join(PROJ, "results")
OM2 = 2 * np.pi / (12.42 / 24)
AZ_SECTION = 108.9          # 深端→浅端方位角（度）


def harmonic(sig, t, nh=2):
    """对时间序列 sig(t) 拟合 1..nh 阶谐波，返回每阶的振幅与相位（度）。"""
    cols = []
    for k in range(1, nh + 1):
        cols += [np.cos(k * OM2 * t), np.sin(k * OM2 * t)]
    cols.append(np.ones_like(t))
    X = np.stack(cols, 1)
    ok = np.isfinite(sig)
    if ok.sum() < 10 * (2 * nh + 1):
        return None
    B = np.linalg.lstsq(X[ok], sig[ok], rcond=None)[0]
    out = {}
    for k in range(1, nh + 1):
        re, im = B[2 * k - 2], B[2 * k - 1]
        out["A%d" % k] = float(np.hypot(re, im))
        out["phi%d" % k] = float(np.degrees(np.arctan2(-im, re)))
    return out


def load_adcp(f):
    ds = xr.open_dataset(f)
    sp = ds["speed"].values.astype(float)        # (bin, time)，单位 cm/s，缺测=100000
    dr = ds["direction"].values.astype(float)
    sp = np.where(sp >= 99999.0, np.nan, sp) / 100.0   # → m/s
    dr = np.where(dr >= 99999.0, np.nan, dr)
    t = ds["time"].values
    bins = ds["bin"].values
    d0 = float(ds["depth0"]) if "depth0" in ds else 0.0
    ds.close()
    z = bins + d0                          # 绝对深度 m
    tt = (t - t[0]) * 1.0                  # 天
    u = sp * np.cos(np.radians(dr - AZ_SECTION))
    return z, tt, u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="tja1")
    args = ap.parse_args()

    prof = {}
    for f in sorted(glob.glob(os.path.join(ADCP_DIR, "*.nc"))):
        tag = os.path.basename(f).replace(".nc", "")
        z, t, u = load_adcp(f)
        A2 = np.full(len(z), np.nan); A4 = np.full(len(z), np.nan); P2 = np.full(len(z), np.nan)
        for j in range(len(z)):
            h = harmonic(u[j], t, 2)
            if h:
                A2[j], A4[j], P2[j] = h["A1"], h["A2"], h["phi1"]
        prof[tag] = dict(z=z, A2=A2, A4=A4, P2=P2)
        good = np.isfinite(A2)
        print("%-18s 有效层 %2d/%2d  M2 %.3f–%.3f m/s  M4/M2 中位 %.2f"
              % (tag, good.sum(), len(z),
                 np.nanmin(A2), np.nanmax(A2),
                 np.nanmedian(A4[good] / np.maximum(A2[good], 1e-6))))

    # ---- 模式：TJA1 沿断面若干位置 ----
    s = np.load(os.path.join(PROJ, "data", "ml", "schism_2dv_%s.npz" % args.case))
    u, t_m, xk, H = s["u"], s["t"], s["x_km"], s["H"]
    w = 30
    u, t_m = u[w:], t_m[w:]
    T, nx, nz = u.shape
    zlev = np.linspace(0, 1, nz)          # σ 坐标
    picks = [np.argmin(np.abs(xk - v)) for v in [240, 200, 160, 120]]
    mprof = {}
    for ix in picks:
        # 该列每个 σ 层用局地水深换算绝对深度
        Hloc = H[ix]
        Am2 = np.zeros(nz); Am4 = np.zeros(nz); Pm2 = np.zeros(nz)
        for j in range(nz):
            h = harmonic(u[:, ix, j], t_m, 2)
            Am2[j], Am4[j], Pm2[j] = h["A1"], h["A2"], h["phi1"]
        mprof[ix] = dict(x=float(xk[ix]), H=float(Hloc),
                         z=zlev * Hloc, A2=Am2, A4=Am4, P2=Pm2)
        print("模式 x=%6.1f km (H=%6.0f m)  M2 峰值 %.3f m/s  M4/M2 中位 %.2f"
              % (xk[ix], Hloc, Am2.max(), np.median(Am4 / np.maximum(Am2, 1e-6))))

    # ---------------- 图 ----------------
    fig = plt.figure(figsize=(16, 9.6))
    gs = fig.add_gridspec(2, 3, hspace=.32, wspace=.26)

    # (1) 实测 M2 剖面
    ax = fig.add_subplot(gs[0, 0])
    cols = plt.cm.tab10(np.linspace(0, 1, len(prof)))
    for c, (tag, d) in zip(cols, prof.items()):
        g = np.isfinite(d["A2"])
        ax.plot(d["A2"][g], d["z"][g], "o-", ms=3.5, lw=1.2, color=c, label=tag)
    ax.invert_yaxis(); ax.set_xlabel("M2 振幅 (m/s)"); ax.set_ylabel("深度 (m)")
    ax.set_title("实测：M2 振幅垂向剖面"); ax.grid(alpha=.3)
    ax.legend(fontsize=7.2, loc="lower right")

    # (2) 模式 M2 剖面
    ax = fig.add_subplot(gs[0, 1])
    for c, (ix, d) in zip(cols, mprof.items()):
        ax.plot(d["A2"], d["z"], "-", lw=2, color=c,
                label="x=%.0f km (H=%.0f m)" % (d["x"], d["H"]))
    ax.invert_yaxis(); ax.set_xlabel("M2 振幅 (m/s)"); ax.set_ylabel("深度 (m)")
    ax.set_title("TJA1 模式：M2 振幅垂向剖面"); ax.grid(alpha=.3); ax.legend(fontsize=8)

    # (3) 量级对比（两两最近的一对）
    ax = fig.add_subplot(gs[0, 2])
    near = prof.get("ADCP1_Buoy1")
    m250 = mprof[picks[0]]
    if near is not None:
        g1 = np.isfinite(near["A2"]) & (near["z"] <= 246)
        ax.plot(near["A2"][g1], near["z"][g1], "o-", color="tab:orange",
                ms=4, lw=1.5, label="Buoy1 实测 (14–246 m)")
    ok = m250["z"] <= 300
    ax.plot(m250["A2"][ok], m250["z"][ok], "-", color="tab:blue", lw=2.4,
            label="TJA1 x=%.0f km 模式 (上部 300 m)" % m250["x"])
    ax.invert_yaxis(); ax.set_xlabel("M2 振幅 (m/s)"); ax.set_ylabel("深度 (m)")
    ax.set_title("最近一对的量级对比（相距 92 km）")
    ax.grid(alpha=.3); ax.legend(fontsize=8)

    # (4) M4/M2 比
    ax = fig.add_subplot(gs[1, 0])
    names, vals, cs = [], [], []
    for tag, d in prof.items():
        g = np.isfinite(d["A2"]) & (d["A2"] > 1e-3)
        names.append(tag.replace("ADCP", "A").replace("_", "\n"))
        vals.append(np.nanmedian(d["A4"][g] / d["A2"][g])); cs.append("tab:gray")
    for ix, d in mprof.items():
        g = d["A2"] > 1e-3
        names.append("模式\nx=%.0f" % d["x"])
        vals.append(np.median(d["A4"][g] / d["A2"][g])); cs.append("tab:blue")
    ax.bar(range(len(names)), vals, color=cs)
    for i, v in enumerate(vals):
        ax.text(i, v + .012, "%.2f" % v, ha="center", fontsize=8.5)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=7, rotation=90)
    ax.set_ylabel("M4 / M2"); ax.set_title("非线性强度：M4/M2 比（中位）")
    ax.set_ylim(0, max(vals) * 1.35); ax.grid(alpha=.3, axis="y")

    # (5) M2 相位随深度
    ax = fig.add_subplot(gs[1, 1])
    for c, (tag, d) in zip(cols, prof.items()):
        g = np.isfinite(d["P2"])
        ax.plot(d["P2"][g], d["z"][g], "o-", ms=3, lw=1.2, color=c, label=tag)
    for c, (ix, d) in zip(cols, mprof.items()):
        ax.plot(d["P2"], d["z"], "-", lw=2, ls="--", color=c, alpha=.85)
    ax.invert_yaxis(); ax.set_xlabel("M2 相位 (度)"); ax.set_ylabel("深度 (m)")
    ax.set_title("M2 相位随深度（虚线=模式）"); ax.grid(alpha=.3)
    ax.legend(fontsize=6.8, loc="lower right")

    # (6) 说明框
    ax = fig.add_subplot(gs[1, 2]); ax.axis("off")
    txt = (
        "可比性边界\n\n"
        "水深（关键）\n"
        "  Buoy1/Mooring1  1614 m\n"
        "  Buoy4/Mooring4  3693 m\n"
        "  Buoy2/Mooring2  3800 m\n"
        "  Mooring5        3929 m\n"
        "  TJA1 断面 560–2750 m\n"
        "  → 只有 Buoy1 找得到同水深\n"
        "    的断面位置，其余 3 站在\n"
        "    断面上没有对应深度。\n\n"
        "ADCP 覆盖\n"
        "  最深 848 m，只测上层。\n\n"
        "位置\n"
        "  Buoy1 (116.0°E,19.67°N)\n"
        "  距 TJA1 浅端 (116.0°E,20.5°N)\n"
        "  约 92 km，不在断面上。\n\n"
        "时间\n"
        "  实测 2014 年真实海洋；\n"
        "  模式为理想 2DV 算例。\n"
        "  → 只比统计量，不比逐帧。\n\n"
        "口径\n"
        "  u 已投影到断面方向 108.9°\n"
        "  (深端→浅端)，与模式同向。\n\n"
        "结论强度\n"
        "  量级一致 ≠ 预测正确。\n"
        "  这里只回答「模式有没有\n"
        "  算到对的量级与结构」。"
    )
    ax.text(.02, .98, txt, va="top", ha="left", fontsize=9.5,
            bbox=dict(fc="#f7f7f7", ec="0.6", lw=.8, pad=.6))

    plt.suptitle("实测 ADCP vs TJA1 模式：M2 振幅 / M4-M2 比 / 相位", fontsize=13, y=.97)
    o = os.path.join(RES, "obs_vs_model_tja1.png")
    plt.savefig(o, dpi=135, bbox_inches="tight")
    print("\n已写", o)


if __name__ == "__main__":
    main()
