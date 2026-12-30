# -*- coding: utf-8 -*-
"""198_diag_r11.py —— r11（陆坡海绵层 inu_uv）诊断：驻波有没有被吸掉、正压潮有没有被带坏。

输入： data/ml/schism_2dv_r11.npz（197 导出）、schism_2dv_r10.npz（193 导出）
      schism_2dv_r11/design_sponge.json、uv_nudge.gr3、design.json
输出：
  results/schism_r11_结果_4_结果场.png    起转 / Hovmoeller / 沿程振幅相位 / x–z / 模态振幅+海绵 / 能通量
  results/schism_r11_对比_5_r10vsr11.png   r10（无海绵）vs r11（海绵）六面板
  results/schism_r11_诊断_数据.json

口径与 195 完全一致（LATE_T=3 d；斜压 u′=u−层厚加权 u_bt；M2 复振幅 = c0+i·c1，Re[U e^{-iωt}]）。
"""
import os, json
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
M2 = 1.405189028e-4
RHO0 = 1000.0
LATE_T = 3.0


def load(name):
    d = np.load(os.path.join(NEW, "data", "ml", name + ".npz"))
    return dict(u=d["u"].astype(float), z=d["z"].astype(float), elev=d["elev"].astype(float),
                t=d["t"].astype(float), x_km=d["x_km"].astype(float), H=d["H"].astype(float),
                nx=int(d["nx"]), nz=int(d["nz"]))


def layer_w(z):
    dz = -np.diff(z, axis=-1)
    w = np.empty_like(z)
    w[..., 0] = 0.5 * dz[..., 0]
    w[..., 1:-1] = 0.5 * (dz[..., :-1] + dz[..., 1:])
    w[..., -1] = 0.5 * dz[..., -1]
    return np.maximum(w, 0)


def m2_complex(y, t, late):
    ts = t * 86400.0
    A = np.column_stack([np.cos(M2 * ts), np.sin(M2 * ts), np.ones_like(ts), ts / 86400.0])
    ns = int(np.asarray(late).sum())
    if ns == 0:
        return np.zeros(y.shape[1:], complex)
    c = np.linalg.pinv(A[late]) @ y[late].reshape(ns, -1)
    return (c[0] + 1j * c[1]).reshape(y.shape[1:])


def design_phi():
    """复刻 195：用 192 的 ts.ic + 深端 H 解 mode-1，返回 (zg, Wp, c1, iw2)。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("mk10", os.path.join(HERE, "192_make_r10_case.py"))
    mk = importlib.util.module_from_spec(spec); spec.loader.exec_module(mk)
    src = os.path.join(NEW, "schism_2dv_r09")
    _, _, lon, lat, Hall = mk.read_hgrid(os.path.join(src, "hgrid.gr3"))
    dep_ic, T_ic, S_ic = mk.read_ts_ic(os.path.join(src, "ts.ic"))
    rho = mk.unesco_rho(T_ic, S_ic)
    zic = -dep_ic
    zmid = 0.5 * (zic[:-1] + zic[1:])
    N2m = -mk.G / mk.RHO0 * np.diff(rho) / np.diff(zic)
    o = np.argsort(zmid)
    zg, W, Wp, c1, iw2, c2 = mk.mode1(zmid[o], N2m[o], float(Hall[0]))
    return mk, zg, Wp, c1, iw2


def analyze(d, zg, Wp, c1, iw2):
    t, x, H = d["t"], d["x_km"], d["H"]
    late = t >= LATE_T
    w = layer_w(d["z"])
    ws = w.sum(-1)
    ubt = (d["u"] * w).sum(-1) / ws
    up = d["u"] - ubt[..., None]
    zm = d["z"][late].mean(0)
    wm = w[late].mean(0)

    Uel = m2_complex(d["elev"], t, late)
    Uup = m2_complex(up, t, late)
    Ubt = m2_complex(ubt, t, late)
    amp_el, ph_el = np.abs(Uel), np.degrees(np.angle(Uel)) % 360
    amp_up, ph_up = np.abs(Uup), np.degrees(np.angle(Uup)) % 360
    amp_bt = np.abs(Ubt)

    nx = d["nx"]
    a_mode = np.zeros(nx, complex)
    for j in range(nx):
        phi = np.interp(-zm[j], zg, Wp)
        a_mode[j] = np.sum(wm[j] * Uup[j] * phi) / (c1 * np.sum(wm[j] * phi ** 2))
    F_mode = 0.5 * RHO0 * c1 ** 3 * np.abs(a_mode) ** 2 * iw2 / 1e3

    up_rms = np.sqrt((np.abs(up) ** 2 * w / ws[..., None]).mean(axis=(1, 2)))
    bt_rms = np.sqrt((np.abs(ubt) ** 2).mean(1))
    el_std = d["elev"].std(1)

    um = d["u"][late].mean(0)
    um_s = um[:, -1]

    seg = (x >= 5) & (x <= 120)
    a_seg = amp_up[seg, -1]
    swr_surf = float(a_seg.max() / max(a_seg.min(), 1e-12))
    am_seg = np.abs(a_mode[seg])
    swr_mode = float(am_seg.max() / max(am_seg.min(), 1e-12))

    # 早/晚窗对比（t 3–6 d vs 6–10 d；r10 10 d 也有）
    late2 = (t >= 6)
    Uup_e = m2_complex(up, t, (t >= 3) & (t < 6))
    Uup_l = m2_complex(up, t, late2)
    drift = float(np.abs(np.abs(Uup_e) - np.abs(Uup_l)).max() / max(np.abs(Uup_l).max(), 1e-12))

    return dict(t=t, x=x, H=H, late=late, w=w, ws=ws, ubt=ubt, up=up, zm=zm, wm=wm,
                Uel=Uel, Uup=Uup, Ubt=Ubt, amp_el=amp_el, ph_el=ph_el, amp_up=amp_up,
                ph_up=ph_up, amp_bt=amp_bt, a_mode=a_mode, F_mode=F_mode,
                up_rms=up_rms, bt_rms=bt_rms, el_std=el_std, um_s=um_s,
                swr_surf=swr_surf, swr_mode=swr_mode, drift=drift)


def load_sponge_profile(x):
    sg = json.load(open(os.path.join(NEW, "schism_2dv_r11", "design_sponge.json")))
    L = open(os.path.join(NEW, "schism_2dv_r11", "uv_nudge.gr3")).read().split("\n")
    nx = len(x)
    sig = np.array([float(L[2 + i].split()[3]) for i in range(nx)])
    return sig, sg


def main():
    mk, zg, Wp, c1, iw2 = design_phi()
    dj = json.load(open(os.path.join(NEW, "schism_2dv_r10", "design.json")))
    d10, d11 = load("schism_2dv_r10"), load("schism_2dv_r11")
    m10 = analyze(d10, zg, Wp, c1, iw2)
    m11 = analyze(d11, zg, Wp, c1, iw2)
    sig, sg = load_sponge_profile(m11["x"])

    # 1D 正压 BVP 设计值（沿 x）
    import importlib.util
    spec = importlib.util.spec_from_file_location("mk10b", os.path.join(HERE, "192_make_r10_case.py"))
    mk2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(mk2)
    eta_bvp, u_bvp = mk2.barotropic_1d(m11["H"], m11["x"])

    x = m11["x"]
    j0 = int(np.argmin(np.abs(x - 5.0)))
    num = dict(r10=dict(swr_surf=m10["swr_surf"], swr_mode=m10["swr_mode"],
                        amp_el_deep=float(m10["amp_el"][0]), amp_el_shal=float(m10["amp_el"][-1]),
                        amp_el_med=float(np.median(m10["amp_el"][2:-2])),
                        a_mode_max=float(np.abs(m10["a_mode"]).max()),
                        a_mode_max_x=float(x[np.abs(m10["a_mode"]).argmax()]),
                        a_mode_x5=float(np.abs(m10["a_mode"][j0])),
                        F_x5=float(m10["F_mode"][j0]), F_max=float(m10["F_mode"].max()),
                        up_surf_max=float(m10["amp_up"][:, -1].max()),
                        drift=m10["drift"], meanflow_surf_absmax=float(np.abs(m10["um_s"]).max())),
               r11=dict(swr_surf=m11["swr_surf"], swr_mode=m11["swr_mode"],
                        amp_el_deep=float(m11["amp_el"][0]), amp_el_shal=float(m11["amp_el"][-1]),
                        amp_el_med=float(np.median(m11["amp_el"][2:-2])),
                        a_mode_max=float(np.abs(m11["a_mode"]).max()),
                        a_mode_max_x=float(x[np.abs(m11["a_mode"]).argmax()]),
                        a_mode_x5=float(np.abs(m11["a_mode"][j0])),
                        F_x5=float(m11["F_mode"][j0]), F_max=float(m11["F_mode"].max()),
                        up_surf_max=float(m11["amp_up"][:, -1].max()),
                        drift=m11["drift"], meanflow_surf_absmax=float(np.abs(m11["um_s"]).max())),
               design=dict(c1=c1, A=dj["A"], F_in=dj["flux_kW_per_m"], eta_deep=dj["eta_deep"],
                           ubt_deep=dj["ubt_deep"]),
               sponge=dict(sigma_max=sg["sigma_max"], x1=sg["x1_km"], x2=sg["x2_km"], S=sg["S_actual"]))
    json.dump(num, open(os.path.join(RES, "schism_r11_诊断_数据.json"), "w"), ensure_ascii=False, indent=2)
    print(json.dumps(num, ensure_ascii=False, indent=2))

    # ================= 图 4 · r11 结果场 =================
    fig, ax = plt.subplots(2, 3, figsize=(18, 11), layout="constrained")
    t = m11["t"]

    a = ax[0, 0]
    a.plot(t, m11["up_rms"], color="#1f4e79", lw=1.8, label="rms(u′) 斜压")
    a.plot(t, m11["bt_rms"], color="#2e8b57", lw=1.2, label="rms(u_bt) 正压")
    a.axvline(2.0, color="k", lw=0.8, ls=":")
    a.set_xlabel("t / 天"); a.set_ylabel("rms 速度 / (m/s)")
    a.legend(fontsize=8); a.set_ylim(0, max(0.2, 1.1 * m11["up_rms"].max()))
    a.set_title("(a) 起转：ramp 2 d 后", fontsize=11)

    a = ax[0, 1]
    v = np.percentile(np.abs(m11["up"][:, :, -1]), 99.5)
    pc = a.pcolormesh(x, t, m11["up"][:, :, -1], cmap="RdBu_r", vmin=-v, vmax=v, shading="nearest")
    fig.colorbar(pc, ax=a, pad=0.01).set_label("u′ 表层 / (m/s)", fontsize=8.5)
    a.axhline(3.0, color="#666", lw=0.8, ls=":")
    a.set_xlabel("x / km"); a.set_ylabel("t / 天")
    a.set_title("(b) 表层斜压 u′ Hovmoeller（r11 海绵）", fontsize=11)

    a = ax[1, 0]
    a.axvspan(sg["x1_km"], sg["x2_km"], color="#f2c94c", alpha=0.18, lw=0)
    a.plot(x, m11["amp_up"][:, -1], color="#1f4e79", lw=1.8, label="表层 u′ M2")
    a.set_xlabel("x / km"); a.set_ylabel("|u′| M2 / (m/s)")
    a2 = a.twinx()
    a2.plot(x, np.degrees(np.unwrap(np.radians(m11["ph_up"][:, -1]))), ".", ms=3, color="#d35400", alpha=0.7)
    a2.set_ylabel("表层 u′ 相位 / °", fontsize=8.5, color="#d35400")
    a.set_title("(c) 沿程 M2 斜压振幅/相位（黄带=海绵 x %.0f–%.0f km）" % (sg["x1_km"], sg["x2_km"]), fontsize=11)
    a.legend(fontsize=8)

    a = ax[1, 1]
    X2 = np.broadcast_to(x[:, None], m11["zm"].shape)
    pc = a.pcolormesh(X2.T, m11["zm"].T, m11["amp_up"].T, cmap="magma", vmin=0,
                      vmax=max(0.05, float(m11["amp_up"].max())), shading="nearest")
    fig.colorbar(pc, ax=a, pad=0.01).set_label("|u′| M2 / (m/s)", fontsize=8.5)
    a.fill_between(x, m11["H"], m11["H"].max() * 1.02, color="#d9d9d9", lw=0)
    a.plot(x, m11["H"], color="k", lw=0.8); a.invert_yaxis()
    a.set_ylim(m11["H"].max() * 1.02, 0); a.set_xlim(0, x[-1])
    a.set_xlabel("x / km"); a.set_ylabel("深度 / m")
    a.set_title("(d) |u′| M2 x–z 断面", fontsize=11)

    a = ax[0, 2]
    a.axvspan(sg["x1_km"], sg["x2_km"], color="#f2c94c", alpha=0.18, lw=0)
    a.plot(x, np.abs(m11["a_mode"]), color="#b03a2e", lw=1.6, label="|a(x)| r11")
    a.axhline(dj["A"], color="k", ls="--", lw=1.0, label="设计入射 A=%.1f m" % dj["A"])
    a.set_xlabel("x / km"); a.set_ylabel("mode-1 位移振幅 |a| / m")
    a2 = a.twinx()
    a2.fill_between(x, sig * 1e4, color="#f2c94c", alpha=0.6)
    a2.set_ylabel("σ(x) / 1e-4 s⁻¹", fontsize=8.5, color="#8a6d00")
    a.set_title("(e) mode-1 对称振幅 |a(x)| 与海绵 σ(x)", fontsize=11)
    a.legend(fontsize=8)

    a = ax[1, 2]
    a.axvspan(sg["x1_km"], sg["x2_km"], color="#f2c94c", alpha=0.18, lw=0)
    a.plot(x, m11["F_mode"], color="#b03a2e", lw=1.6, label="r11")
    a.axhline(dj["flux_kW_per_m"], color="k", ls="--", lw=1.0, label="入射 %.2f kW/m" % dj["flux_kW_per_m"])
    a.set_xlabel("x / km"); a.set_ylabel("mode-1 能通量 F / (kW/m)")
    a.legend(fontsize=8)
    a.set_title("(f) mode-1 能通量沿 x（r11）", fontsize=11)

    fig.suptitle("r11 结果：陆坡海绵层 inu_uv（σ_max=%.2e s⁻¹，∫σdx/c=%.1f）" % (sg["sigma_max"], sg["S_actual"]),
                 fontsize=14)
    fig.savefig(os.path.join(RES, "schism_r11_结果_4_结果场.png"), dpi=160)
    plt.close(fig)

    # ================= 图 5 · r10 vs r11 =================
    fig, ax = plt.subplots(2, 3, figsize=(18, 10.5), layout="constrained")
    a = ax[0, 0]
    a.axvspan(sg["x1_km"], sg["x2_km"], color="#f2c94c", alpha=0.18, lw=0)
    a.plot(x, m10["amp_up"][:, -1], color="#999", lw=1.4, label="r10（无海绵）")
    a.plot(x, m11["amp_up"][:, -1], color="#1f4e79", lw=1.8, label="r11（海绵）")
    a.set_xlabel("x / km"); a.set_ylabel("表层 |u′| M2 / (m/s)"); a.legend(fontsize=8)
    a.set_title("(a) 表层斜压 M2 振幅：r10 驻波 vs r11", fontsize=11)

    a = ax[0, 1]
    a.axvspan(sg["x1_km"], sg["x2_km"], color="#f2c94c", alpha=0.18, lw=0)
    a.plot(x, m10["ph_up"][:, -1], ".", ms=3, color="#999", label="r10")
    a.plot(x, m11["ph_up"][:, -1], ".", ms=3, color="#1f4e79", label="r11")
    a.set_xlabel("x / km"); a.set_ylabel("表层 u′ 相位 / °"); a.set_ylim(0, 360); a.legend(fontsize=8)
    a.set_title("(b) 相位沿 x：r10 有 180° 跳变，r11 连续？", fontsize=11)

    a = ax[0, 2]
    a.axvspan(sg["x1_km"], sg["x2_km"], color="#f2c94c", alpha=0.18, lw=0)
    a.plot(x, np.abs(m10["a_mode"]), color="#999", lw=1.4, label="r10")
    a.plot(x, np.abs(m11["a_mode"]), color="#b03a2e", lw=1.8, label="r11")
    a.axhline(dj["A"], color="k", ls="--", lw=1.0)
    a.set_xlabel("x / km"); a.set_ylabel("|a(x)| / m"); a.legend(fontsize=8)
    a.set_title("(c) mode-1 对称振幅 |a(x)|（虚线=设计入射 %.1f m）" % dj["A"], fontsize=11)

    a = ax[1, 0]
    a.axvspan(sg["x1_km"], sg["x2_km"], color="#f2c94c", alpha=0.18, lw=0)
    a.plot(x, m10["F_mode"], color="#999", lw=1.4, label="r10")
    a.plot(x, m11["F_mode"], color="#b03a2e", lw=1.8, label="r11")
    a.axhline(dj["flux_kW_per_m"], color="k", ls="--", lw=1.0)
    a.set_xlabel("x / km"); a.set_ylabel("F / (kW/m)"); a.legend(fontsize=8)
    a.set_title("(d) mode-1 能通量：r10 被放大 7 倍，r11 应保持入射量级", fontsize=11)

    a = ax[1, 1]
    a.axvspan(sg["x1_km"], sg["x2_km"], color="#f2c94c", alpha=0.18, lw=0)
    a.plot(x, m10["amp_el"], color="#999", lw=1.4, label="r10")
    a.plot(x, m11["amp_el"], color="#1f4e79", lw=1.8, label="r11")
    a.plot(x, np.abs(eta_bvp), color="k", ls="--", lw=1.2, label="1D BVP 设计")
    a.set_xlabel("x / km"); a.set_ylabel("M2 水位振幅 / m"); a.legend(fontsize=8)
    a.set_title("(e) 水位 M2 振幅：r10 内部放大到 0.43，r11 是否回到 0.30–0.302", fontsize=11)

    a = ax[1, 2]
    a.axis("off")
    rows = [
        ["指标", "r10（无海绵）", "r11（海绵）"],
        ["表层 |u′| 驻波比 (5–120 km)", "%.1f" % m10["swr_surf"], "%.1f" % m11["swr_surf"]],
        ["|a| 驻波比 (5–120 km)", "%.1f" % m10["swr_mode"], "%.1f" % m11["swr_mode"]],
        ["|a| max @ x", "%.1f m @ %.0f km" % (np.abs(m10["a_mode"]).max(), x[np.abs(m10["a_mode"]).argmax()]),
         "%.1f m @ %.0f km" % (np.abs(m11["a_mode"]).max(), x[np.abs(m11["a_mode"]).argmax()])],
        ["|a| @ x=5 km（应≈%.1f）" % dj["A"], "%.1f m" % np.abs(m10["a_mode"][j0]), "%.1f m" % np.abs(m11["a_mode"][j0])],
        ["F @ x=5 km（设计 %.2f）" % dj["flux_kW_per_m"], "%.2f" % m10["F_mode"][j0], "%.2f" % m11["F_mode"][j0]],
        ["F max", "%.2f" % m10["F_mode"].max(), "%.2f" % m11["F_mode"].max()],
        ["内部水位振幅中位", "%.3f m" % np.median(m10["amp_el"][2:-2]), "%.3f m" % np.median(m11["amp_el"][2:-2])],
        ["早/晚窗振幅漂移", "%.0f%%" % (100 * m10["drift"]), "%.0f%%" % (100 * m11["drift"])],
        ["时均表层流 |max|", "%.2f m/s" % np.abs(m10["um_s"]).max(), "%.2f m/s" % np.abs(m11["um_s"]).max()],
    ]
    tb = a.table(cellText=rows[1:], colLabels=rows[0], loc="center", cellLoc="left")
    tb.auto_set_font_size(False); tb.set_fontsize(7.6); tb.scale(1.0, 1.45)
    tb.auto_set_column_width([0, 1, 2])
    a.set_title("(f) 关键指标：r10 vs r11", fontsize=11)

    fig.suptitle("r10（硬边界 → 驻波）vs r11（陆坡海绵层）：同一断面/强迫，只多了 inu_uv 海绵", fontsize=14)
    fig.savefig(os.path.join(RES, "schism_r11_对比_5_r10vsr11.png"), dpi=160)
    plt.close(fig)
    print("已写图：schism_r11_结果_4_结果场.png / schism_r11_对比_5_r10vsr11.png")


if __name__ == "__main__":
    main()