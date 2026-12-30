# -*- coding: utf-8 -*-
"""195_diag_r10.py —— r10 跑完后的诊断：和 r09 同口径的 M2 谐波 / 模态 / 能通量检验 + 对比图。

输入：
  CELT_DATA_ROOT/data/ml/schism_2dv_r10.npz （193_export_r10_ml.py 导出，已沿断面投影）
  CELT_DATA_ROOT/data/ml/schism_2dv_r09.npz （137 导出，只有 horizontalVelX → 这里从原始 nc 重投影）
  CELT_DATA_ROOT/schism_2dv_r09/outputs/*.nc
输出：
  results/schism_r10_结果_2_结果场.png      起转 / Hovmoeller / M2 振幅相位 / x–z / 垂向结构 / 模态通量
  results/schism_r10_对比_3_r09vsr10.png    关键指标 r09 vs r10
  results/schism_r10_诊断_数据.json

口径（与 191 一致）：
  - M2 谐波拟合只用 t>=3 d：[cos(ωt), sin(ωt), 1, t]
  - 斜压 u' = u - 层厚加权垂向平均 u_bt
  - 复振幅 U = c0 + i·c1（Re[U e^{-iωt}]），相位 = arg U 度
"""
import os, json, glob
import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Hiragino Sans GB", "PingFang HK", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
RES = os.path.join(PROJ, "results")
NEW = os.environ.get("CELT_DATA_ROOT",
                     "/Users/miaorunqiao/mrq/mrqq/haixing/Linear_Internal_Wave_model/new/celt-residual-nn")
M2 = 1.405189028e-4
G = 9.81
RHO0 = 1000.0
LATE_T = 3.0


# --------------------------------------------------------------------- 读 r09（重投影）
def _idx(p):
    return int(os.path.basename(p).split("_")[-1].split(".")[0])


def load_r09_projected():
    case = os.path.join(NEW, "schism_2dv_r09")
    L = open(os.path.join(case, "hgrid.gr3")).read().split("\n")
    ne, np_ = (int(v) for v in L[1].split()[:2])
    nx = np_ // 2
    lon = np.array([float(L[2 + i].split()[1]) for i in range(nx)])
    lat = np.array([float(L[2 + i].split()[2]) for i in range(nx)])
    H = np.array([float(L[2 + i].split()[3]) for i in range(nx)])
    dE = (lon[-1] - lon[0]) * np.cos(np.radians(0.5 * (lat[0] + lat[-1])))
    dN = lat[-1] - lat[0]
    th = np.arctan2(dN, dE)
    ux, uy = np.cos(th), np.sin(th)

    def do(prefix, key):
        out = {}
        for f in sorted(glob.glob(os.path.join(case, "outputs", prefix + "_*.nc")), key=_idx):
            with h5py.File(f, "r") as h:
                a = np.array(h[key])
            if a.shape[0] == 0:
                continue
            out[_idx(f)] = a[0]
        return out

    vx = do("horizontalVelX", "horizontalVelX")
    vy = do("horizontalVelY", "horizontalVelY")
    zc = do("zCoordinates", "zCoordinates")
    el = do("out2d", "elevation")
    T = sorted(set(vx) & set(vy) & set(zc) & set(el))
    u = np.stack([(vx[i][:nx] * ux + vy[i][:nx] * uy).astype("f4") for i in T])
    z = np.stack([np.maximum(-zc[i][:nx], 0.0).astype("f4") for i in T])
    e = np.stack([np.asarray(el[i][:nx], "f4") for i in T])
    t = np.array(T, dtype="f8") * 1.5 / 24.0
    dl = np.diff(lon) * np.pi / 180 * np.cos(np.radians(0.5 * (lat[1:] + lat[:-1]))) * 6371.0
    dn = np.diff(lat) * np.pi / 180 * 6371.0
    x = np.concatenate([[0], np.cumsum(np.hypot(dl, dn))])
    return dict(u=u, z=z, elev=e, t=t, x_km=x, H=H, nx=nx, nz=u.shape[-1])


def load_r10():
    d = np.load(os.path.join(NEW, "data", "ml", "schism_2dv_r10.npz"))
    return dict(u=d["u"].astype(float), z=d["z"].astype(float), elev=d["elev"].astype(float),
                t=d["t"].astype(float), x_km=d["x_km"].astype(float), H=d["H"].astype(float),
                nx=int(d["nx"]), nz=int(d["nz"]))


# --------------------------------------------------------------------- 工具
def layer_w(z):
    """z: (..., nz) 深度（正向下，k=0 底） → 层厚权重。"""
    dz = -np.diff(z, axis=-1)
    w = np.empty_like(z)
    w[..., 0] = 0.5 * dz[..., 0]
    w[..., 1:-1] = 0.5 * (dz[..., :-1] + dz[..., 1:])
    w[..., -1] = 0.5 * dz[..., -1]
    return np.maximum(w, 0)


def m2_complex(y, t, late):
    ts = t * 86400.0
    A = np.column_stack([np.cos(M2 * ts), np.sin(M2 * ts), np.ones_like(ts), ts / 86400.0])
    Ai = np.linalg.pinv(A[late])
    ns = int(np.asarray(late).sum())
    if ns == 0:
        return np.zeros(y.shape[1:], complex)
    c = Ai @ y[late].reshape(ns, -1)
    U = (c[0] + 1j * c[1]).reshape(y.shape[1:])
    return U


def mean_state(d):
    u, z = d["u"], d["z"]
    late = d["t"] >= LATE_T
    w = layer_w(z)
    ws = w.sum(-1)
    ubt = (u * w).sum(-1) / ws
    up = u - ubt[..., None]
    return late, w, ws, ubt, up


# --------------------------------------------------------------------- 主
def main():
    d10 = load_r10()
    d09 = load_r09_projected()
    num = {}

    # ================= r10 =================
    t = d10["t"]; x = d10["x_km"]; H = d10["H"]
    late, w, ws, ubt, up = mean_state(d10)
    elev = d10["elev"]
    nt, nx, nz = d10["u"].shape
    zm = d10["z"][late].mean(0)             # (nx, nz) 平均深度
    wm = w[late].mean(0)

    Uel = m2_complex(elev, t, late)
    Uup = m2_complex(up, t, late)
    Ubt = m2_complex(ubt, t, late)
    amp_el, ph_el = np.abs(Uel), np.degrees(np.angle(Uel)) % 360
    amp_up, ph_up = np.abs(Uup), np.degrees(np.angle(Uup)) % 360
    amp_bt = np.abs(Ubt)

    wm_sum = wm.sum(1)
    up_rms = np.sqrt((np.abs(up) ** 2 * w / ws[..., None]).mean(axis=(1, 2)))
    bt_rms = np.sqrt((np.abs(ubt) ** 2).mean(1))
    el_std = elev.std(1)

    um = d10["u"][late].mean(0)             # 时均流 (nx,nz)
    um_s = um[:, -1]
    um_dep = (um * wm).sum(1) / wm_sum

    # 稳定性：early-late 两段谐波对比
    late2 = t >= 6.0
    Uup_early = m2_complex(up, t, (t >= 3.0) & (t < 6.0))
    amp_up_early = np.abs(Uup_early)
    Uup_late = m2_complex(up, t, t >= 6.0)
    amp_up_late = np.abs(Uup_late)

    # 模态投影：用 design 的 W' φ(z)（192 脚本里同一条路径）
    import importlib.util
    spec = importlib.util.spec_from_file_location("mk10", os.path.join(HERE, "192_make_r10_case.py"))
    mk = importlib.util.module_from_spec(spec); spec.loader.exec_module(mk)
    dj = json.load(open(os.path.join(NEW, "schism_2dv_r10", "design.json")))
    src = os.path.join(NEW, "schism_2dv_r09")
    _, _, lon, lat, Hall = mk.read_hgrid(os.path.join(src, "hgrid.gr3"))
    Hx = Hall[:nx]
    dep_ic, T_ic, S_ic = mk.read_ts_ic(os.path.join(src, "ts.ic"))
    rho = mk.unesco_rho(T_ic, S_ic)
    zic = -dep_ic
    zmid = 0.5 * (zic[:-1] + zic[1:])
    N2m = -mk.G / mk.RHO0 * np.diff(rho) / np.diff(zic)
    o = np.argsort(zmid)
    zg, W, Wp, c1, iw2, c2 = mk.mode1(zmid[o], N2m[o], float(Hx[0]))
    A_bc = dj["A"]

    # 每个 x 的 φ(z)（按 zm 插值）→ 复模态振幅 a(x)
    a_mode = np.zeros(nx, complex)
    for j in range(nx):
        phi = np.interp(-zm[j], zg, Wp)          # depth → z=-depth
        wj = wm[j]
        a_mode[j] = (np.sum(wj * Uup[j] * phi)) / (c1 * np.sum(wj * phi ** 2))
    F_mode = 0.5 * RHO0 * c1 ** 3 * np.abs(a_mode) ** 2 * iw2 / 1e3  # kW/m

    # 相位速度（用表层 u' 相位，在 x∈[5,120] km 区间 unwrap）
    seg = (x >= 5) & (x <= 120)
    ph_u = np.degrees(np.unwrap(np.radians(ph_up[:, -1])))
    slope_deg_per_km = float(np.polyfit(x[seg], ph_u[seg], 1)[0])
    kx_rad = slope_deg_per_km * (np.pi / 180.0) / 1000.0      # rad/m（deg/km → rad/m）
    c_ph = M2 / kx_rad if kx_rad != 0 else np.nan
    # 振幅起伏（驻波度）= std/mean along 5..120
    a_seg = amp_up[seg, -1]
    swr = float(a_seg.max() / max(a_seg.min(), 1e-9))

    # 深端（x=1km 附近）垂向结构 vs 设计 φ
    j0 = int(np.argmin(np.abs(x - 5.0)))
    phi0 = np.interp(-zm[j0], zg, Wp)
    U0 = Uup[j0]
    pred0 = c1 * A_bc * phi0 * np.exp(0j)   # 预期（入射，相位 0）
    corr0 = float(np.abs(np.vdot(pred0, U0)) / (np.linalg.norm(pred0) * np.linalg.norm(U0)))

    num["r10"] = dict(
        nt=nt, nx=nx, nz=nz, t_end=float(t[-1]),
        elev=dict(deep_amp=float(amp_el[0]), deep_ph=float(ph_el[0]),
                  shal_amp=float(amp_el[-1]), shal_ph=float(ph_el[-1]),
                  interior_amp_min=float(amp_el[2:-2].min()), interior_amp_max=float(amp_el[2:-2].max()),
                  interior_amp_median=float(np.median(amp_el[2:-2])),
                  phase_x0_100_200=[float(ph_el[0]), float(ph_el[int(np.argmin(np.abs(x - 100)))]), float(ph_el[-1])]),
        bc=dict(eta_deep=dj["eta_deep"], eta_shal=dj["eta_shal"], ubt_deep=dj["ubt_deep"],
                ubt_shal=dj["ubt_shal"], c1=c1, A=A_bc, F_in=dj["flux_kW_per_m"]),
        up=dict(amp_max=float(amp_up.max()), amp_max_x=float(x[np.unravel_index(amp_up.argmax(), amp_up.shape)[0]]),
                amp_max_k=int(np.unravel_index(amp_up.argmax(), amp_up.shape)[1]),
                surf_max=float(amp_up[:, -1].max()), surf_max_x=float(x[amp_up[:, -1].argmax()]),
                surf_x5=float(amp_up[j0, -1]), surf_seg_mean=float(a_seg.mean()),
                bt_surf_max=float(amp_bt.max()),
                phase_slope_deg_per_km=float(slope_deg_per_km), c_phase=float(c_ph),
                amp_max_over_min_seg=swr,
                early_vs_late_rel=float(np.abs(amp_up_early - amp_up_late).max() / max(amp_up_late.max(), 1e-12))),
        meanflow=dict(surf_max=float(um_s.max()), absmax=float(np.abs(um_s).max()),
                      absmax_x=float(x[np.abs(um_s).argmax()]),
                      surf_xmax=float(x[um_s.argmax()]),
                      depth_absmax=float(np.abs(um_dep).max()), depth_absmax_x=float(x[np.abs(um_dep).argmax()]),
                      rms=float(np.sqrt((um ** 2 * wm).sum() / wm_sum.sum())),
                      total_rms=float(np.sqrt((d10["u"][late] ** 2 * w[late]).sum() / w[late].sum()))),
        spinup=dict(rms_peak=float(up_rms.max()), t_peak=float(t[up_rms.argmax()]),
                    rms_late=float(up_rms[late].mean()), el_std_late=float(el_std[late].mean())),
        mode=dict(A_deep=float(np.abs(a_mode[j0])), A_max=float(np.abs(a_mode).max()),
                  A_max_x=float(x[np.abs(a_mode).argmax()]),
                  F_deep=float(F_mode[j0]), F_max=float(F_mode.max()),
                  F_min_interior=float(F_mode[x < 190].min()),
                  corr_with_design_at_x5=corr0,
                  corr_phase_deg=float(np.degrees(np.angle(np.vdot(pred0, U0)))))
    )

    # ================= r09 =================
    t9 = d09["t"]; x9 = d09["x_km"]
    late9, w9, ws9, ubt9, up9 = mean_state(d09)
    Uel9 = m2_complex(d09["elev"], t9, late9)
    Uup9 = m2_complex(up9, t9, late9)
    amp_el9, ph_el9 = np.abs(Uel9), np.degrees(np.angle(Uel9)) % 360
    amp_up9, ph_up9 = np.abs(Uup9), np.degrees(np.angle(Uup9)) % 360
    um9 = d09["u"][late9].mean(0)
    num["r09"] = dict(
        elev=dict(deep_amp=float(amp_el9[0]), shal_amp=float(amp_el9[-1]),
                  interior_amp_min=float(amp_el9[2:-2].min()), interior_amp_max=float(amp_el9[2:-2].max()),
                  interior_amp_median=float(np.median(amp_el9[2:-2]))),
        up=dict(surf_max=float(amp_up9[:, -1].max()),
                surf_max_x=float(x9[amp_up9[:, -1].argmax()]),
                amp_max=float(amp_up9.max())),
        meanflow=dict(surf_max=float(um9[:, -1].max()), absmax=float(np.abs(um9[:, -1]).max()),
                      surf_xmax=float(x9[um9[:, -1].argmax()])),
    )

    # ================= 图 2 · r10 结果场 =================
    fig, ax = plt.subplots(2, 3, figsize=(18, 11), layout="constrained")

    a = ax[0, 0]
    a.plot(t, up_rms, color="#1f4e79", lw=1.8, label="rms(u′) 斜压（层厚加权）")
    a.plot(t, bt_rms, color="#2e8b57", lw=1.3, label="rms(u_bt) 正压")
    a.axvline(2.0, color="k", lw=0.8, ls=":")
    a.axvline(3.0, color="#888", lw=0.8, ls="--")
    a.set_xlabel("t / 天"); a.set_ylabel("rms 速度 / (m/s)")
    a.legend(fontsize=8); a.set_ylim(0, max(0.3, 1.15 * up_rms.max()))
    a2 = a.twinx()
    a2.plot(t, el_std, color="#888", lw=0.9, alpha=0.7)
    a2.set_ylabel("域内水位标准差 / m", fontsize=8.5, color="#666"); a2.tick_params(axis="y", colors="#666")
    a.set_title("(a) 起转：ramp(2 d) 后趋稳", fontsize=11)
    a.text(0.03, 0.80, "rms 峰 %.3f @ %.1f d；late 平均 %.3f m/s" % (
        num["r10"]["spinup"]["rms_peak"], num["r10"]["spinup"]["t_peak"], num["r10"]["spinup"]["rms_late"]),
        transform=a.transAxes, fontsize=8.2, bbox=dict(fc="white", ec="#aaa", alpha=0.9, boxstyle="round,pad=0.3"))

    a = ax[0, 1]
    pc = a.pcolormesh(x, t, up[:, :, -1], cmap="RdBu_r", vmin=-0.3, vmax=0.3, shading="nearest")
    cb = fig.colorbar(pc, ax=a, pad=0.01); cb.set_label("u′ 表层 (k=−1) / (m/s)", fontsize=8.5)
    a.axhline(2.0, color="k", lw=1.0, ls="--"); a.axhline(3.0, color="#666", lw=0.8, ls=":")
    a.set_xlabel("x / km"); a.set_ylabel("t / 天")
    a.set_title("(b) 表层斜压 u′ Hovmoeller：波前自深端传向浅端（约 2 天），其后驻波", fontsize=11)

    a = ax[1, 0]
    k_mid = nz // 2
    a.plot(x, amp_up[:, -1], color="#1f4e79", lw=1.8, label="表层 (k=%d)" % (nz - 1))
    a.plot(x, amp_up[:, k_mid], color="#2e8b57", lw=1.2, label="中层 (k=%d)" % k_mid)
    a.plot(x, amp_up[:, 8], color="#8e44ad", lw=1.2, label="近底 (k=8)")
    a.set_xlabel("x / km"); a.set_ylabel("斜压 M2 振幅 / (m/s)")
    a.legend(fontsize=7.5)
    a2 = a.twinx()
    a2.plot(x, np.degrees(np.unwrap(np.radians(ph_up[:, -1]))), ".", ms=3, color="#d35400", alpha=0.7)
    a2.set_ylabel("表层 u′ 相位（解缠）/ °", fontsize=8.5, color="#d35400"); a2.tick_params(axis="y", colors="#d35400")
    a.set_title("(c) 沿程 M2 斜压振幅/相位：节点 ~50/107/161 km，相位 180° 跳变（驻波）", fontsize=11)
    a.text(0.03, 0.90, "线性拟合 %.2f°/km（驻波，斜率≠相速；设计 c₁=%.2f）" % (
        num["r10"]["up"]["phase_slope_deg_per_km"], c1),
        transform=a.transAxes, fontsize=8.0,
        bbox=dict(fc="white", ec="#aaa", alpha=0.9, boxstyle="round,pad=0.3"))

    a = ax[1, 1]
    X2 = np.broadcast_to(x[:, None], zm.shape)
    pc = a.pcolormesh(X2.T, zm.T, amp_up.T, cmap="magma", vmin=0, vmax=max(0.15, float(amp_up.max())), shading="nearest")
    cb = fig.colorbar(pc, ax=a, pad=0.01); cb.set_label("斜压 M2 振幅 / (m/s)", fontsize=8.5)
    a.fill_between(x, H, H.max() * 1.02, color="#d9d9d9", lw=0)
    a.plot(x, H, color="k", lw=0.8); a.invert_yaxis()
    a.set_ylim(H.max() * 1.02, 0); a.set_xlim(0, x[-1])
    a.set_xlabel("x / km"); a.set_ylabel("深度 / m")
    a.set_title("(d) 斜压 M2 振幅 x–z 断面", fontsize=11)

    a = ax[1, 2]
    a.plot(amp_up[j0], zm[j0], color="#1f4e79", lw=1.6, label="模型 |U′| @x=%.0f km" % x[j0])
    a.plot(c1 * A_bc * np.abs(np.interp(-zm[j0], zg, Wp)), zm[j0], color="#c0392b", ls="--", lw=1.2,
           label="设计 mode-1 形状（0.15 m/s）")
    a.invert_yaxis(); a.set_ylim(H.max(), 0)
    a.set_xlabel("|u′| / (m/s)"); a.set_ylabel("深度 / m"); a.legend(fontsize=8)
    a.set_title("(e) 深端垂向结构：模型 vs 设计 mode-1（相关 %.2f）" % corr0, fontsize=11)

    a = ax[0, 2]
    a.plot(x, F_mode, color="#b03a2e", lw=1.6)
    a.axhline(dj["flux_kW_per_m"], color="k", ls="--", lw=1.0)
    a.text(2, dj["flux_kW_per_m"] * 1.05, "边界入射 %.2f kW/m" % dj["flux_kW_per_m"], fontsize=8)
    a.set_xlabel("x / km"); a.set_ylabel("模态-1 能通量 F / (kW/m)")
    a.set_title("(f) mode-1 能通量沿 x（投影到设计 φ）", fontsize=11)
    a.text(0.40, 0.85, "F 深端 %.2f，最大 %.2f" % (F_mode[j0], F_mode.max()),
           transform=a.transAxes, fontsize=8.0, bbox=dict(fc="white", ec="#aaa", alpha=0.9, boxstyle="round,pad=0.3"))

    fig.suptitle("r10 结果：斜压内潮从深端入射 → 向浅端传播（%d 帧，1 h/帧）" % nt, fontsize=14)
    fig.savefig(os.path.join(RES, "schism_r10_结果_2_结果场.png"), dpi=160)
    plt.close(fig)

    # ================= 图 3 · r09 vs r10 =================
    fig, ax = plt.subplots(2, 3, figsize=(18, 10.5), layout="constrained")
    a = ax[0, 0]
    a.plot(x9, amp_up9[:, -1], color="#999", lw=1.4, label="r09 表层 u′ M2")
    a.plot(x, amp_up[:, -1], color="#1f4e79", lw=1.8, label="r10 表层 u′ M2")
    a.set_xlabel("x / km"); a.set_ylabel("M2 振幅 / (m/s)"); a.legend(fontsize=8)
    a.set_title("(a) 表层斜压 M2 振幅：r09 与 r10（两者都是驻波型）", fontsize=11)

    a = ax[0, 1]
    a.plot(x9, ph_up9[:, -1], ".", ms=2.5, color="#999", label="r09")
    a.plot(x, ph_up[:, -1], ".", ms=3, color="#1f4e79", label="r10")
    a.set_xlabel("x / km"); a.set_ylabel("表层 u′ 相位 / °"); a.set_ylim(0, 360); a.legend(fontsize=8)
    a.set_title("(b) 相位沿 x：r09、r10 都出现 180° 跳变（驻波节点）", fontsize=11)

    a = ax[0, 2]
    a.plot(x9, um9[:, -1], color="#999", lw=1.4, label="r09 表层时均")
    a.plot(x, um_s, color="#c0392b", lw=1.6, label="r10 表层时均")
    a.axhline(0, color="k", lw=0.5)
    a.set_xlabel("x / km"); a.set_ylabel("时均流速 / (m/s)"); a.legend(fontsize=8)
    a.set_title("(c) 时均流：r09 深端 −1.6 m/s → r10 −0.88 m/s（仍有表层出流）", fontsize=11)

    a = ax[1, 0]
    a.plot(x9, amp_el9, color="#999", lw=1.4, label="r09 M2 水位振幅")
    a.plot(x, amp_el, color="#1f4e79", lw=1.8, label="r10 M2 水位振幅")
    a.set_xlabel("x / km"); a.set_ylabel("M2 水位振幅 / m"); a.legend(fontsize=8)
    a.set_title("(d) 正压水位：r09 被钉 0/0.1 → r10 边界 0.300/0.302（BVP），内部放大到 0.43", fontsize=11)

    a = ax[1, 1]
    a.plot(x9, ph_el9, ".", ms=2.5, color="#999", label="r09")
    a.plot(x, ph_el, ".", ms=3, color="#1f4e79", label="r10")
    a.set_xlabel("x / km"); a.set_ylabel("M2 水位相位 / °"); a.set_ylim(0, 360)
    a.set_title("(e) 水位相位沿 x", fontsize=11)

    a = ax[1, 2]
    a.axis("off")
    rows = [
        ["指标", "r09", "r10"],
        ["边界水位", "常数 0.1 m / 0", "M2 0.300∠0° → 0.3024∠14.1°"],
        ["边界 u", "垂向均匀，两端硬钉", "正压 + 深端 mode-1 0.15 m/s"],
        ["表层 u′ M2 max", "%.2f m/s @ %.0f km" % (num["r09"]["up"]["surf_max"], num["r09"]["up"]["surf_max_x"]),
         "%.2f m/s @ %.0f km" % (num["r10"]["up"]["surf_max"], num["r10"]["up"]["surf_max_x"])],
        ["水位振幅内部", "%.2f–%.2f m" % (num["r09"]["elev"]["interior_amp_min"], num["r09"]["elev"]["interior_amp_max"]),
         "%.4f–%.4f m" % (num["r10"]["elev"]["interior_amp_min"], num["r10"]["elev"]["interior_amp_max"])],
        ["时均表层流 |max|", "%.2f m/s" % num["r09"]["meanflow"]["absmax"],
         "%.2f m/s @ %.0f km" % (num["r10"]["meanflow"]["absmax"], num["r10"]["meanflow"]["absmax_x"])],
        ["相位", "驻波（节点 54 km）", "驻波（节点 50/107/161 km）"],
        ["深端模态相关", "—", "%.2f" % corr0],
        ["能通量", "—", "%.2f kW/m（边界 %.2f）" % (num["r10"]["mode"]["F_deep"], dj["flux_kW_per_m"])],
    ]
    tb = a.table(cellText=rows[1:], colLabels=rows[0], loc="center", cellLoc="left")
    tb.auto_set_font_size(False); tb.set_fontsize(7.8); tb.scale(1.0, 1.55)
    tb.auto_set_column_width([0, 1, 2])
    a.set_title("(f) 关键指标对照", fontsize=11)

    fig.suptitle("r09 vs r10：同一条断面、同一套层结/地形，只换了边界强迫", fontsize=14)
    fig.savefig(os.path.join(RES, "schism_r10_对比_3_r09vsr10.png"), dpi=160)
    plt.close(fig)

    json.dump(num, open(os.path.join(RES, "schism_r10_诊断_数据.json"), "w"), ensure_ascii=False, indent=2)
    print(json.dumps(num, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()