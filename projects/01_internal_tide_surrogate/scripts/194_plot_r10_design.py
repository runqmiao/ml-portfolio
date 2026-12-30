# -*- coding: utf-8 -*-
"""194_plot_r10_design.py —— r10 算例设计图（强迫是怎么定的）。

读 schism_2dv_r10/design.json，重算 mode-1 特征函数与 1D 正压 BVP，画 2×3：
  (a) 断面位置图               (b) 地形 + 两端边界强迫标称值
  (c) 初始层结 N²(z)           (d) mode-1 结构 W(z) 与 u1(z)
  (e) 边界强迫时间序列（前 4 天）(f) 1D 正压 BVP 解沿 x
输出：results/schism_r10_设计_1_强迫设计.png
"""
import os, json, importlib.util
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Hiragino Sans GB", "PingFang HK", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
RES = os.path.join(PROJ, "results")
NEW = os.environ.get("CELT_DATA_ROOT",
                     "/Users/miaorunqiao/mrq/mrqq/haixing/Linear_Internal_Wave_model/new/celt-residual-nn")
SRC = os.path.join(NEW, "schism_2dv_r09")
DST = os.path.join(NEW, "schism_2dv_r10")
BATHY = os.path.join(NEW, "data", "real", "scs_public", "bathy_scs_005.npz")

spec = importlib.util.spec_from_file_location("mk10", os.path.join(HERE, "192_make_r10_case.py"))
mk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mk)


def main():
    dj = json.load(open(os.path.join(DST, "design.json")))
    ne, np_, lon, lat, H = mk.read_hgrid(os.path.join(SRC, "hgrid.gr3"))
    nx = np_ // 2
    Hx = H[:nx]
    x = mk.xkm(lon, lat, nx)
    dep_ic, T_ic, S_ic = mk.read_ts_ic(os.path.join(SRC, "ts.ic"))
    rho = mk.unesco_rho(T_ic, S_ic)
    zic = -dep_ic
    zmid = 0.5 * (zic[:-1] + zic[1:])
    N2mid = -mk.G / mk.RHO0 * np.diff(rho) / np.diff(zic)
    o = np.argsort(zmid)
    zmid, N2mid = zmid[o], N2mid[o]
    H0 = float(Hx[0])
    zg, W, Wp, c1, iw2, c2 = mk.mode1(zmid, N2mid, H0)
    A = dj["A"]
    u1 = c1 * A * Wp
    eta, ubt = mk.barotropic_1d(Hx, x * 1000.0)

    # ---- 图
    fig, ax = plt.subplots(2, 3, figsize=(18, 11.2), layout="constrained")

    # (a) 位置图
    b = np.load(BATHY)
    blon, blat, bH = b["lon"], b["lat"], b["H"]
    Z = np.where(bH < 0, bH, np.nan)
    a = ax[0, 0]
    a.pcolormesh(blon, blat, Z, cmap="gist_earth", vmin=-6500, vmax=0, shading="auto", rasterized=True)
    a.contour(blon, blat, Z, levels=[-3000, -2000, -1000, -500], colors="k", linewidths=0.3, alpha=0.35)
    a.contourf(blon, blat, (bH > 0).astype(float), levels=[0.5, 1.5], colors=["#eae4d3"], zorder=1)
    a.plot(lon[:nx], lat[:nx], color="#c0392b", lw=3.0, solid_capstyle="round", zorder=5)
    a.plot(lon[0], lat[0], "o", color="#c0392b", ms=6, zorder=6)
    a.plot(lon[nx - 1], lat[nx - 1], "s", color="#c0392b", ms=6, zorder=6)
    a.annotate("深端 3536 m：mode-1 内潮入射\nη=M2 0.300 m∠0°", (lon[0], lat[0]), xytext=(8, -52),
               textcoords="offset points", fontsize=8.3, color="#c0392b",
               bbox=dict(fc="white", ec="none", alpha=0.85, boxstyle="round,pad=0.2"))
    a.annotate("浅端 79 m：辐射出口\nη=0.3024 m∠14.1°", (lon[nx - 1], lat[nx - 1]),
               xytext=(-150, 16), textcoords="offset points", fontsize=8.3, color="#c0392b",
               bbox=dict(fc="white", ec="none", alpha=0.85, boxstyle="round,pad=0.2"))
    a.set_xlim(116.8, 122.6); a.set_ylim(19.4, 23.6)
    a.set_xlabel("经度 / °E", fontsize=9); a.set_ylabel("纬度 / °N", fontsize=9)
    a.set_title("(a) r10 断面（与 r09 同一断面，202 km，走向 %.0f°）" % dj["theta_deg"], fontsize=11)
    a.grid(alpha=0.2, ls=":")

    # (b) 地形 + 边界标称
    a = ax[0, 1]
    a.fill_between(x, 0, Hx, color="#bcd3e6", lw=0)
    a.plot(x, Hx, color="#1f4e79", lw=1.6)
    a.axhline(0, color="k", lw=0.6); a.invert_yaxis()
    a.set_xlim(0, x[-1]); a.set_ylim(Hx.max() * 1.06, 0)
    a.text(0.01, 0.97,
           "OB1 深端 (x=0, H=%.0f m)\n"
           "  η: M2 谐波 %.3f m ∠0°  (iettype=3)\n"
           "  u: u_bt %.4f m/s ∠%.1f° + mode-1 |u|max %.2f"
           % (H0, dj["eta_deep"]["amp"], dj["ubt_deep"]["amp"], dj["ubt_deep"]["ph"], dj["U1_max"]),
           transform=a.transAxes, va="top", fontsize=8.0,
           bbox=dict(fc="white", ec="#888", alpha=0.92, boxstyle="round,pad=0.3"))
    a.text(0.42, 0.52,
           "OB2 浅端 (x=%.0f km, H=%.0f m)\n"
           "  η: %.4f m ∠%.2f°\n"
           "  u: u_bt %.4f m/s ∠%.2f°"
           % (x[-1], Hx[-1], dj["eta_shal"]["amp"], dj["eta_shal"]["ph"],
              dj["ubt_shal"]["amp"], dj["ubt_shal"]["ph"]),
           transform=a.transAxes, va="top", fontsize=8.0,
           bbox=dict(fc="white", ec="#888", alpha=0.92, boxstyle="round,pad=0.3"))
    a.set_xlabel("沿断面 x / km（深→浅）", fontsize=9); a.set_ylabel("水深 H / m", fontsize=9)
    a.set_title("(b) 地形与两端边界（都由 1D 正压 BVP 给出，自洽）", fontsize=11)

    # (c) 初始层结 N²
    a = ax[0, 2]
    mN = N2mid > 0
    a.semilogx(N2mid[mN], zmid[mN], color="#1f6f8b", lw=1.6)
    a.set_ylim(-H0, 0); a.set_xlim(1e-9, 1e-3)
    a.set_xlabel("N² / s⁻²（对数轴）", fontsize=9); a.set_ylabel("z / m", fontsize=9)
    a.set_title("(c) 初始层结 N²(z)（ts.ic 的 T，S≡34.8，UNESCO1980）", fontsize=11)
    a.axvline(mk.M2 ** 2, color="#c0392b", ls="--", lw=1.2)
    a.text(mk.M2 ** 2 * 1.25, -H0 * 0.08, "ω²=%.2e\n（N² 处处 > ω²）" % mk.M2 ** 2,
           fontsize=7.5, color="#c0392b")
    a.text(0.02, 0.03,
           "c₁=%.3f m/s  c₂=%.3f m/s\nN²min=%.2e s⁻² (%.1f ω²)"
           % (dj["c1"], dj["c2"], dj["N2_min"], dj["N2_min"] / dj["omega2"]),
           transform=a.transAxes, fontsize=8.2,
           bbox=dict(fc="white", ec="#aaa", alpha=0.92, boxstyle="round,pad=0.3"))
    a.grid(alpha=0.3, ls=":")

    # (d) mode-1 结构
    a = ax[1, 0]
    a.plot(W, zg, color="#1f4e79", lw=1.8, label="W(z)：等密度面位移（无量纲，max=1）")
    a.axvline(0, color="k", lw=0.5)
    a.set_ylim(-H0, 0); a.set_xlabel("W（等密度面位移）", color="#1f4e79", fontsize=9)
    a.set_ylabel("z / m", fontsize=9); a.tick_params(axis="x", colors="#1f4e79")
    a2 = a.twiny()
    a2.plot(u1, zg, color="#c0392b", lw=1.8, label="u₁(z)=c₁·A·W′(z)（m/s）")
    a2.set_xlabel("u₁(z) / (m·s⁻¹)（t=0 相位）", color="#c0392b", fontsize=9)
    a2.tick_params(axis="x", colors="#c0392b")
    iz = int(np.argmin(np.abs(Wp)))           # 零交叉 (最接近 0 的位置) —— 用符号变化找
    sc = np.where(np.diff(np.sign(Wp)) != 0)[0]
    zc = float(0.5 * (zg[sc[0]] + zg[sc[0] + 1])) if len(sc) else np.nan
    if len(sc):
        a2.axhline(zc, color="#888", ls=":", lw=1.0)
        a2.text(-0.148, zc - 120, "u₁=0 于 %.0f m" % (-zc), fontsize=7.8, color="#444")
    a.set_title("(d) mode-1 本征结构：W 全层同号；u=W′ 表底反号（这才是 mode-1）", fontsize=10.5)
    a.text(0.03, 0.08,
           "A=%.2f m（等密度面位移振幅）\n|u₁|max=%.2f m/s @ 表层\n能通量 F=%.2f kW/m"
           % (A, dj["U1_max"], dj["flux_kW_per_m"]),
           transform=a.transAxes, fontsize=8.2,
           bbox=dict(fc="white", ec="#aaa", alpha=0.92, boxstyle="round,pad=0.3"))
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, fontsize=7.2, loc="center right", bbox_to_anchor=(1.0, 0.42), framealpha=1.0)

    # (e) 边界强迫时间序列（前 4 天，含 ramp）
    a = ax[1, 1]
    tt = np.arange(0, 4.0, 1 / 96)             # 天
    ts = tt * 86400.0
    ramp = np.tanh(2.0 * tt / 2.0)
    ed = ramp * dj["eta_deep"]["amp"] * np.cos(mk.M2 * ts)
    es = ramp * dj["eta_shal"]["amp"] * np.cos(mk.M2 * ts - np.radians(dj["eta_shal"]["ph"]))
    a.plot(tt, ed, color="#1f4e79", lw=1.5, label="深端 η（0.300 m∠0°）")
    a.plot(tt, es, color="#c0392b", lw=1.3, ls="--", label="浅端 η（0.3024 m∠14.1°）")
    a.axhline(0, color="k", lw=0.5)
    a.set_xlabel("t / 天", fontsize=9); a.set_ylabel("η / m", fontsize=9)
    a.set_ylim(-0.36, 0.36)
    a2 = a.twinx()
    u1s = ramp * u1[-1] * np.cos(mk.M2 * ts)      # 深端表层 u1
    a2.plot(tt, u1s, color="#2e8b57", lw=1.3, label="深端表层 u₁(t)（−0.15 m/s）")
    a2.set_ylabel("u₁ 表层 / (m/s)", fontsize=9, color="#2e8b57"); a2.tick_params(axis="y", colors="#2e8b57")
    a2.set_ylim(-0.2, 0.2)
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="lower left")
    a.set_title("(e) 边界强迫与 ramp=tanh(2t/2 d)：前 2 天平滑起转", fontsize=11)

    # (f) 1D 正压 BVP 解沿 x
    a = ax[1, 2]
    a.plot(x, np.abs(eta), color="#1f4e79", lw=1.6, label="|η̃|")
    a.set_ylim(0.298, 0.304)
    a.set_xlabel("x / km", fontsize=9); a.set_ylabel("|η| / m", fontsize=9, color="#1f4e79")
    a.tick_params(axis="y", colors="#1f4e79")
    a2 = a.twinx()
    a2.plot(x, np.degrees(np.angle(eta)), color="#d35400", lw=1.4, label="相位（滞后）")
    a2.set_ylabel("相位 / °", fontsize=9, color="#d35400"); a2.tick_params(axis="y", colors="#d35400")
    a3 = a.twinx()
    a3.spines["right"].set_position(("axes", 1.16))
    a3.semilogy(x, np.abs(ubt), color="#2e8b57", lw=1.4, label="|u_bt|")
    a3.set_ylabel("|u_bt| / (m/s)", fontsize=9, color="#2e8b57"); a3.tick_params(axis="y", colors="#2e8b57")
    a.set_title("(f) 1D 正压 BVP：η 0.300→0.3024 m，相位 0→14.1°，u_bt 0.003→0.106 m/s", fontsize=10.5)
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    h3, l3 = a3.get_legend_handles_labels()
    a.legend(h1 + h2 + h3, l1 + l2 + l3, fontsize=7.5, loc="upper left")

    fig.suptitle("r10 设计：两端 M2 谐波水位（1D 正压 BVP 自洽）+ 深端 mode-1 内潮入射 + 3D 辐射 nudging",
                 fontsize=14)
    out = os.path.join(RES, "schism_r10_设计_1_强迫设计.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("已写", out)


if __name__ == "__main__":
    main()