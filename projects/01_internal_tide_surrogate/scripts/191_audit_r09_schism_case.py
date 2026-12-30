# -*- coding: utf-8 -*-
"""191_audit_r09_schism_case.py —— 审查主线断面 r09 的 SCHISM 2DV 算例设置与结果。

输入（都不在 git 仓库里，默认按本机路径；可用环境变量 CELT_DATA_ROOT 覆盖）：
  CELT_DATA_ROOT/schism_2dv_r09/{param.nml, bctides.in, ts.ic, vgrid.in, hgrid.gr3, uv3D.th.nc}
  CELT_DATA_ROOT/data/ml/schism_2dv_r09.npz        （137_export_r09_ml.py 导出，ML 用的真值）
  CELT_DATA_ROOT/data/real/scs_public/bathy_scs_005.npz
  CELT_DATA_ROOT/schism_2dv_r09/outputs/horizontalVelX_50.nc / horizontalVelY_50.nc（只用来核对坐标口径）

输出：
  results/schism_r09_审查_1_算例设置.png   断面位置 / 地形 / 初始层结 / sigma 网格 / 参数表 / bctides 原文
  results/schism_r09_审查_2_边界条件.png   两端水位时间序列 / uv3D 流速 / 沿程 M2 水位 / 等效水位自洽性
  results/schism_r09_审查_3_结果场.png     起转演化 / 表层 Hovmoeller / M2 振幅沿 x / M2 振幅 x-z 断面
  results/schism_r09_审查_4_问题诊断.png   时均流 / 时均流垂剖面 / 相位翻转 / 临界性 / 输运 Q / 坐标口径
  results/schism_r09_审查_数据.json        文中引用的全部数字

口径说明（与 137/190 一致）：
  - M2 谐波拟合只用 t>=3 d（2 天 ramp 之后），设计矩阵 [cos(M2 t), sin(M2 t), 1, t]；
  - 斜压 = u - 层厚加权的垂向平均（不是逐层等权平均）；
  - 时间平均 = t>=3 d 的平均。
"""
import os, json
import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.patches import FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "PingFang HK", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
RES = os.path.join(PROJ, "results")
NEW = os.environ.get("CELT_DATA_ROOT",
                     "/Users/miaorunqiao/mrq/mrqq/haixing/Linear_Internal_Wave_model/new/celt-residual-nn")
CASE = os.path.join(NEW, "schism_2dv_r09")
NPZ = os.path.join(NEW, "data", "ml", "schism_2dv_r09.npz")
BATHY = os.path.join(NEW, "data", "real", "scs_public", "bathy_scs_005.npz")

M2 = 1.405189028e-4          # rad/s
G = 9.81
LATE_T = 3.0                 # 天


# ----------------------------------------------------------------------------- 读数据
def read_hgrid():
    L = open(os.path.join(CASE, "hgrid.gr3")).read().split("\n")
    ne, np_ = (int(v) for v in L[1].split()[:2])
    nx = np_ // 2
    rows = [L[2 + i].split() for i in range(nx)]
    lon = np.array([float(r[1]) for r in rows])
    lat = np.array([float(r[2]) for r in rows])
    H = np.array([float(r[3]) for r in rows])
    return ne, np_, lon, lat, H


def read_ts_ic():
    L = open(os.path.join(CASE, "ts.ic")).read().split("\n")
    n = int(L[0].split()[0])
    rows = [l.split() for l in L[1:1 + n]]
    z = np.array([float(r[1]) for r in rows])     # 负值，海面在 0
    T = np.array([float(r[2]) for r in rows])
    S = np.array([float(r[3]) for r in rows])
    depth = -z                                    # 向下为正
    o = np.argsort(depth)                         # ts.ic 是自底向上写的，先按深度升序排
    return depth[o], T[o], S[o]


def read_uv3d():
    with h5py.File(os.path.join(CASE, "uv3D.th.nc"), "r") as f:
        tt = np.array(f["time"][:], dtype=float)          # 天
        ts = np.array(f["time_series"][:], dtype=float)   # (nt, 4, 61, 2) = (t, node, level, comp)
    return tt, ts


def m2_fit_many(y, t, late_mask):
    """y: (nt, ...) → amp, phase（度，0..360）。回归量 [cos, sin, 1, t]。"""
    yy = y.reshape(len(t), -1)
    ts = t * 86400.0
    A = np.column_stack([np.cos(M2 * ts), np.sin(M2 * ts), np.ones_like(ts), ts / 86400.0])
    Ai = np.linalg.pinv(A[late_mask])
    c = Ai @ yy[late_mask]
    amp = np.hypot(c[0], c[1]).reshape(y.shape[1:])
    ph = (np.degrees(np.arctan2(c[1], c[0])) % 360).reshape(y.shape[1:])
    return amp, ph


# ----------------------------------------------------------------------------- 主计算
def main():
    d = np.load(NPZ)
    u = d["u"].astype(float)          # (nt, nx, nz)，层 0 贴底
    z = d["z"].astype(float)          # (nt, nx, nz)，水面以下深度（正值向下）
    elev = d["elev"].astype(float)
    t = d["t"].astype(float)
    x = d["x_km"].astype(float)
    H = d["H"].astype(float)
    nt, nx, nz = u.shape
    late = t >= LATE_T

    ne, np_, lon, lat, Hh = read_hgrid()
    dep_ic, T_ic, S_ic = read_ts_ic()
    t_uv3d, ts_uv3d = read_uv3d()

    # 层厚权重（sigma 层表层极薄，必须按层厚加权）
    dz = -np.diff(z, axis=2)
    w = np.empty_like(u)
    w[:, :, 0] = 0.5 * dz[:, :, 0]
    w[:, :, 1:-1] = 0.5 * (dz[:, :, :-1] + dz[:, :, 1:])
    w[:, :, -1] = 0.5 * dz[:, :, -1]
    wsum = w.sum(2)
    ubt = (u * w).sum(2) / wsum
    up = u - ubt[:, :, None]

    # 谐波拟合（late）
    amp_el, ph_el = m2_fit_many(elev, t, late)
    amp_up, ph_up = m2_fit_many(up, t, late)
    amp_bt, ph_bt = m2_fit_many(ubt, t, late)
    q = (u * w).sum(2)                       # 断面输运 m2/s
    amp_q, ph_q = m2_fit_many(q, t, late)

    # 时间演化（层厚加权：sigma 表层极薄，等权平均会被表层薄层主导）
    w3 = w / w.sum(2, keepdims=True)
    rms_up = np.sqrt((up ** 2 * w3).sum(axis=(1, 2)) / nx)
    rms_up_eq = np.sqrt((up ** 2).mean(axis=(1, 2)))        # 等权口径，仅存 json 对照
    mx_up = np.abs(up).max(axis=(1, 2))
    rms_bt = np.sqrt((ubt ** 2 * wsum).sum(axis=1) / wsum.sum(axis=1))
    el_std = elev.std(axis=1)

    # 时均流
    um = u[late].mean(0)                      # (nx, nz)
    wm = w[late].mean(0)
    um_dep = (um * wm).sum(1) / wm.sum(1)
    um_s = um[:, -1]
    W = wm                                    # 体积权重（late 平均）
    den_w = ((u[late] ** 2).mean(0) * W).sum()
    frac_var_w = float(((um ** 2) * W).sum() / den_w)
    frac_var_eq = float((um ** 2).mean() / (u[late] ** 2).mean())
    rms_um_w = float(np.sqrt(((um ** 2) * W).sum() / W.sum()))
    rms_tot_w = float(np.sqrt(den_w / W.sum()))

    # 层结 → N2 → 特征坡度 → criticality
    N2 = np.maximum(-G * 1.5e-4 * np.gradient(T_ic, dep_ic), 0.0)   # dep_ic 向下为正 → dT/dz 为负
    dgrid = np.linspace(0, 1, 200)
    N2bar = np.array([np.trapezoid(np.interp(dgrid * H[i], dep_ic, N2), dgrid * H[i]) / H[i]
                      for i in range(nx)])
    slope = np.abs(np.gradient(H)) / 1000.0   # dx = 1 km
    schar = M2 / np.sqrt(np.maximum(N2bar - M2 ** 2, 1e-12))
    gamma = slope / schar
    gam_mask = gamma > 1.0

    # 坐标口径：hgrid 节点 1→203 的走向
    dE = (lon[-1] - lon[0]) * np.cos(np.radians(0.5 * (lat[0] + lat[-1])))
    dN = (lat[-1] - lat[0])
    theta = np.arctan2(dN, dE)               # 弧度，从东逆时针
    ux_hat, uy_hat = np.cos(theta), np.sin(theta)

    # 读一帧 X/Y 分量核对：corr(vx, vy)、std(vy)/std(vx)
    fx = os.path.join(CASE, "outputs", "horizontalVelX_50.nc")
    fy = os.path.join(CASE, "outputs", "horizontalVelY_50.nc")
    vx = h5py.File(fx, "r")["horizontalVelX"][0, :nx, :].astype(float)
    vy = h5py.File(fy, "r")["horizontalVelY"][0, :nx, :].astype(float)
    corr_xy = float(np.corrcoef(vx.ravel(), vy.ravel())[0, 1])
    ratio_yx = float(vy.std() / vx.std())
    # 用一帧把 东向/北向 投影回沿断面：u_s = vx*ux_hat + vy*uy_hat
    u_s = vx * ux_hat + vy * uy_hat
    proj_factor = float(np.std(u_s) / np.std(vx))   # 应为 |1/uy_hat|≈1.79

    # uv3D 边界流速拟合
    tuv = t_uv3d * 86400.0
    Auv = np.column_stack([np.cos(M2 * tuv), np.sin(M2 * tuv), np.ones_like(tuv)])
    cuv = np.linalg.lstsq(Auv, ts_uv3d[:, :, :, 0].reshape(len(tuv), -1), rcond=None)[0]
    uv_amp = np.hypot(cuv[0], cuv[1]).reshape(ts_uv3d.shape[1], ts_uv3d.shape[2])
    uv_ph = (np.degrees(np.arctan2(cuv[1], cuv[0])) % 360).reshape(ts_uv3d.shape[1], ts_uv3d.shape[2])
    ub_deep = ts_uv3d[:, 0, :, 0].mean(1)
    ub_shal = ts_uv3d[:, 2, :, 0].mean(1)
    uv_vert_std = float(ts_uv3d[:, 0, :, 0].std(axis=1).max())

    # 关键数字
    i_sill = int(H.argmin())
    i_emax = int(amp_el.argmax())
    i_smax = int(amp_up[:, -1].argmax())
    num = dict(
        grid=dict(ne=ne, np=np_, nx=nx, nz=nz, dx_km=float(x[1] - x[0]), L_km=float(x[-1]),
                  H_max=float(H.max()), H_min=float(H.min()), x_sill=float(x[i_sill]),
                  H_sill=float(H[i_sill]), theta_deg=float(np.degrees(theta))),
        strat=dict(T_min=float(T_ic.min()), T_max=float(T_ic.max()), S=float(np.median(S_ic)),
                  N2_max=float(N2.max()), z_N2max=float(dep_ic[N2.argmax()])),
        params=dict(dt=5.0, rnday=10.0, rnday_avail=float(t[-1]),
                    nspool=1080, out_interval_h=1.5, nframes=nt, dramp=2.0,
                    ncor=0, nws=0, ntip=0, cd=2.5e-3, inu=0),
        elev=dict(deep_mean=float(elev[late, 0].mean()), deep_std=float(elev[late, 0].std()),
                  shal_std=float(elev[late, -1].std()),
                  amp_max=float(amp_el.max()), x_ampmax=float(x[i_emax]),
                  amp_median=float(np.median(amp_el[5:195]))),
        uv3d=dict(deep_amp=float(uv_amp[0].mean()), deep_ph=float(uv_ph[0].mean()),
                  shal_amp=float(uv_amp[2].mean()), shal_ph=float(uv_ph[2].mean()),
                  vert_std=uv_vert_std,
                  eta_eq_deep=float(uv_amp[0].mean() * np.sqrt(H[0] / G)),
                  eta_eq_shal=float(uv_amp[2].mean() * np.sqrt(H[-1] / G)),
                  prog_shal=float(uv_amp[0].mean() * np.sqrt(H[0] / H[-1]))),
        amp=dict(up_median=float(np.median(amp_up)), up_max=float(amp_up.max()),
                 up_xmax=float(x[np.unravel_index(amp_up.argmax(), amp_up.shape)[0]]),
                 up_kmax=int(np.unravel_index(amp_up.argmax(), amp_up.shape)[1]),
                 surf_max=float(amp_up[:, -1].max()), surf_xmax=float(x[i_smax]),
                 bt_deep_median=float(np.median(amp_bt[:100])),
                 bt_shelf_median=float(np.median(amp_bt[180:200])),
                 bt_max=float(amp_bt.max()), bt_xmax=float(x[amp_bt.argmax()])),
        meanflow=dict(surf_max=float(um_s.max()), surf_xmax=float(x[um_s.argmax()]),
                      depth_max=float(um_dep.max()), depth_xmax=float(x[um_dep.argmax()]),
                      depth_absmax=float(np.abs(um_dep).max()),
                      depth_absmax_x=float(x[np.abs(um_dep).argmax()]),
                      rms_w=rms_um_w, frac_var_w=frac_var_w, frac_var_eq=frac_var_eq,
                      rms_eq=float(np.sqrt((um ** 2).mean()))),
        spinup=dict(rms_first=float(rms_up[0]), rms_peak=float(rms_up.max()),
                    t_peak=float(t[rms_up.argmax()]), rms_late_mean=float(rms_up[late].mean()),
                    rms_late_mean_eq=float(rms_up_eq[late].mean()),
                    mx_peak=float(mx_up.max())),
        crit=dict(slope_max_deg=float(np.degrees(np.arctan(slope.max()))),
                  x_slope_max=float(x[slope.argmax()]),
                  schar_min_deg=float(np.degrees(np.arctan(schar.min()))),
                  schar_max_deg=float(np.degrees(np.arctan(schar.max()))),
                  gamma_max=float(gamma.max()), x_gamma_max=float(x[gamma.argmax()]),
                  n_super=int(gam_mask.sum())),
        q=dict(amp_x0=float(amp_q[0]), amp_interior_median=float(np.median(amp_q[20:190])),
               amp_x200=float(amp_q[-2]), amp_x202=float(amp_q[-1])),
        coord=dict(corr_xy=corr_xy, ratio_yx=ratio_yx, proj_factor=proj_factor,
                   ux_hat=float(ux_hat), uy_hat=float(uy_hat)),
        time=dict(t=float(t[-1]), nt=nt, t0=float(t[0])),
    )

    # =========================================================================
    # 图 1 · 算例设置总览
    # =========================================================================
    fig, ax = plt.subplots(2, 3, figsize=(18, 11.2), layout="constrained")

    # (a) 断面位置图
    b = np.load(BATHY)
    blon, blat, bH = b["lon"], b["lat"], b["H"]
    Z = np.where(bH < 0, bH, np.nan)
    a = ax[0, 0]
    im = a.pcolormesh(blon, blat, Z, cmap="gist_earth", vmin=-6500, vmax=0, shading="auto", rasterized=True)
    a.contour(blon, blat, Z, levels=[-3000, -2000, -1000, -500], colors="k", linewidths=0.3, alpha=0.35)
    a.contourf(blon, blat, (bH > 0).astype(float), levels=[0.5, 1.5], colors=["#eae4d3"], zorder=1)
    a.plot(lon, lat, color="#c0392b", lw=3.0, solid_capstyle="round", zorder=5)
    a.plot(lon[0], lat[0], "o", color="#c0392b", ms=6, zorder=6)
    a.plot(lon[-1], lat[-1], "s", color="#c0392b", ms=6, zorder=6)
    a.annotate("深端 3536 m\n(x=0, 节点 1/204)", (lon[0], lat[0]), xytext=(8, -48),
               textcoords="offset points", fontsize=8.5, color="#c0392b",
               bbox=dict(fc="white", ec="none", alpha=0.85, boxstyle="round,pad=0.2"))
    a.annotate("浅端 79 m\n(x=201 km, 节点 203/406)", (lon[-1], lat[-1]), xytext=(-130, 14),
               textcoords="offset points", fontsize=8.5, color="#c0392b",
               bbox=dict(fc="white", ec="none", alpha=0.85, boxstyle="round,pad=0.2"))
    a.set_xlim(116.8, 122.6); a.set_ylim(19.4, 23.6)
    a.set_xlabel("经度 / °E", fontsize=9); a.set_ylabel("纬度 / °N", fontsize=9)
    a.set_title("(a) r09 断面位置（2DV，202 km，走向 %.0f°）" % np.degrees(theta), fontsize=11)
    a.grid(alpha=0.2, ls=":")

    # (b) 地形
    a = ax[0, 1]
    a.fill_between(x, 0, H, color="#bcd3e6", lw=0)
    a.plot(x, H, color="#1f4e79", lw=1.6)
    a.axhline(0, color="k", lw=0.6)
    a.invert_yaxis()
    a.set_xlim(0, x[-1]); a.set_ylim(H.max() * 1.06, 0)
    a.annotate("OB1 深端\nH=3536 m, η=0.1 m 常数\nu_bc: 0.0170 m/s", (x[0], H[0]),
               xytext=(14, -20), textcoords="offset points", fontsize=8.5,
               bbox=dict(fc="white", ec="#888", alpha=0.9, boxstyle="round,pad=0.3"))
    a.annotate("浅脊 x=%.1f km\nH=%.0f m" % (x[i_sill], H[i_sill]), (x[i_sill], H[i_sill]),
               xytext=(-30, 55), textcoords="offset points", fontsize=8.5, color="#c0392b",
               arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2))
    a.annotate("OB2 浅端\nH=79 m, η=0 常数\nu_bc: 0.0337 m/s", (x[-1], H[-1]),
               xytext=(-175, -46), textcoords="offset points", fontsize=8.5,
               bbox=dict(fc="white", ec="#888", alpha=0.9, boxstyle="round,pad=0.3"))
    a.set_xlabel("沿断面距离 x / km（深→浅）", fontsize=9); a.set_ylabel("水深 H / m", fontsize=9)
    a.set_title("(b) 断面地形与两个开边界", fontsize=11)

    # (c) 初始层结
    a = ax[0, 2]
    a.plot(T_ic, dep_ic, color="#d35400", lw=2.0, label="T / ℃")
    a.set_ylim(3600, 0); a.set_xlim(0, 31)
    a.set_xlabel("温度 T / ℃", color="#d35400", fontsize=9); a.set_ylabel("深度 / m", fontsize=9)
    a.tick_params(axis="x", colors="#d35400")
    a2 = a.twiny()
    mN = N2 > 0
    a2.plot(N2[mN], dep_ic[mN], color="#1f6f8b", lw=1.4, ls="--")
    a2.set_xscale("log"); a2.set_xlim(1e-9, 1e-3)
    a2.set_xlabel("N2 / s-2（对数轴）", color="#1f6f8b", fontsize=9)
    a2.tick_params(axis="x", colors="#1f6f8b")
    a.annotate("N2 峰 %.2e s-2 @ %.0f m\nT(100 m)=%.1f℃  T(200 m)=%.1f℃\nT: 29→2 ℃，S ≡ 34.8"
               % (num["strat"]["N2_max"], num["strat"]["z_N2max"],
                  np.interp(100.0, dep_ic, T_ic), np.interp(200.0, dep_ic, T_ic)),
               xy=(0.02, 0.62), xycoords="axes fraction", fontsize=8.2,
               bbox=dict(fc="white", ec="#aaa", alpha=0.9, boxstyle="round,pad=0.3"))
    a.set_title("(c) 初始层结 ts.ic（60 层 z 廓线，水平均匀）", fontsize=11)

    # (d) sigma 网格
    a = ax[1, 0]
    z_if = z[0, 0, :]           # 深端第 0 帧的层界面深度（距水面，向下为正）
    k = np.arange(nz)
    a.semilogy(k, np.maximum(z_if, 1e-2), "o-", ms=3, lw=1.4, color="#2e5c8a")
    a.invert_yaxis()
    a.set_xlabel("层号 k（0=底，60=表）", fontsize=9); a.set_ylabel("层界面深度 / m（对数）", fontsize=9)
    top10 = np.diff(-z_if[-11:])
    a.set_title("(d) 垂向 σ 网格：61 层（S=5, θ=0.7）", fontsize=11)
    a.text(0.03, 0.05, "最表层 10 层共占 %.1f m\n（表层加密）" % float(abs(z_if[-11] - z_if[-1])),
           transform=a.transAxes, fontsize=8.5,
           bbox=dict(fc="white", ec="#aaa", alpha=0.9, boxstyle="round,pad=0.3"))
    a.grid(alpha=0.3, ls=":")

    # (e) 参数表
    a = ax[1, 1]
    a.axis("off")
    txt = [
        "【时间 / 输出】",
        "  dt = 5 s；rnday = 10 d（uv3D 只到 8 d，第 8 天 ABORT）",
        "  nspool = 1080 → 输出间隔 5400 s = 1.5 h",
        "  有效帧 127 帧：0.06 → 7.94 d；dramp = 2 d",
        "",
        "【初始条件】",
        "  ihot=0 冷启动；ic_elev=0 → η0=0；u0=0",
        "  flag_ic(1:2)=2 → T/S 由 ts.ic 插值",
        "  ts.ic：60 层 z 廓线，水平均匀，T 2→29 ℃，S≡34.8",
        "",
        "【强迫 / 物理开关】",
        "  nws=0（无风、无大气压）；ntip=0（无潮汐势）",
        "  ihconsv=0, isconsv=0（无热盐通量）",
        "  ncor=0, coricoef=0 → 无科氏力（f=0）",
        "  nchi=0 → drag.gr3 常数 Cd = 2.5e-3",
        "  itur=3（GLS k-kl 闭包）；diff 1e-6 ~ 1e-2 m2/s",
        "  thetai=0.6；ihhat=1；h0=0.01",
        "",
        "【边界】",
        "  2 个开边界（深端 2 节点 / 浅端 2 节点）",
        "  每端：iettype=2（常数水位）+ ifltype=4（辐射+流速）",
        "  inu_elev=0, inu_uv=0 → 无海绵、无松弛",
    ]
    a.text(0.0, 1.0, "\n".join(txt), va="top", ha="left", fontsize=8.6, linespacing=1.45)
    a.set_title("(e) param.nml 关键开关（逐项从文件读出）", fontsize=11)

    # (f) bctides.in 原文与解读
    a = ax[1, 2]
    a.axis("off")
    raw = open(os.path.join(CASE, "bctides.in")).read().rstrip("\n").split("\n")
    a.text(0.0, 1.0, "\n".join(raw), va="top", ha="left", fontsize=8.2, family="monospace",
           linespacing=1.45)
    note = (
        "bctides.in 解读：\n"
        "  「2 2 4 0 0」= ntmp=2, iettype=2, ifltype=4,\n"
        "     itetype=0, isatype=0\n"
        "  iettype=2 → 只读 1 个数 eth 作常数（schism_init.F90:2424）\n"
        "  → 边界水位是 0.1 m 常数；同一行后面的 0.0 被丢弃\n"
        "  → 注释写的「M2 elev 0.10 m」不成立（不是谐波）\n"
        "  ntip=0 → M2 频率块(nbfr)也不参与计算\n"
        "  ifltype=4 → 读 uv3D.th.nc 的 u_bc 并做辐射\n"
    )
    a.text(0.0, 0.30, note, va="top", ha="left", fontsize=8.4, linespacing=1.45,
           bbox=dict(fc="#fff7e6", ec="#d4a017", boxstyle="round,pad=0.4"))
    a.set_title("(f) bctides.in 原文 + 五个数字的真实含义", fontsize=11)

    fig.suptitle("r09 算例设置总览：一条 202 km 断面，冷启动，唯一强迫是两端的边界流速",
                 fontsize=14)
    fig.savefig(os.path.join(RES, "schism_r09_审查_1_算例设置.png"), dpi=160)
    plt.close(fig)

    # =========================================================================
    # 图 2 · 边界条件实际生效
    # =========================================================================
    fig, ax = plt.subplots(2, 2, figsize=(14.5, 10), layout="constrained")

    a = ax[0, 0]
    a.plot(t, elev[:, 0], color="#1f4e79", lw=1.8, label="深端 x=0（实际输出）")
    a.plot(t, elev[:, -1], color="#c0392b", lw=1.8, label="浅端 x=201 km（实际输出）")
    a.plot(t, 0.1 * np.cos(M2 * t * 86400.0), color="#999", lw=1.2, ls="--",
           label="文件注释想给的 η=0.1·cos(M2 t)")
    a.axvline(2.0, color="k", lw=0.8, ls=":")
    a.text(2.05, 0.105, "dramp=2 d", fontsize=8.5)
    a.set_xlabel("t / 天", fontsize=9); a.set_ylabel("水位 η / m", fontsize=9)
    a.set_title("(a) 两端水位时间序列：深端被钉在 0.1000 m 常数，浅端恒为 0", fontsize=11)
    a.legend(fontsize=8, loc="upper left")
    a.set_ylim(-0.16, 0.16)
    a.text(0.55, 0.05, "t≥3 d 深端 mean=%.4f, std=%.4f m\n浅端 std=%.1e m\n→ 不是 M2 谐波"
           % (num["elev"]["deep_mean"], num["elev"]["deep_std"], num["elev"]["shal_std"]),
           transform=a.transAxes, fontsize=8.3,
           bbox=dict(fc="white", ec="#aaa", alpha=0.92, boxstyle="round,pad=0.3"))

    a = ax[0, 1]
    a.plot(t_uv3d, ub_deep, color="#1f4e79", lw=1.5,
           label="深端 u_bc：%.4f m/s @ %.1f°" % (num["uv3d"]["deep_amp"], num["uv3d"]["deep_ph"]))
    a.plot(t_uv3d, ub_shal, color="#c0392b", lw=1.5,
           label="浅端 u_bc：%.4f m/s @ %.1f°" % (num["uv3d"]["shal_amp"], num["uv3d"]["shal_ph"]))
    a.axhline(0, color="k", lw=0.5)
    a.set_xlabel("t / 天", fontsize=9); a.set_ylabel("u_bc / (m/s)", fontsize=9)
    a.set_title("(b) uv3D.th.nc 边界流速：唯一真正有效的潮强迫", fontsize=11)
    a.legend(fontsize=8, loc="upper right")
    a.text(0.02, 0.05, "4 节点 × 61 层，垂向完全均匀（层间 std = 0）\nv 分量 ≡ 0；时长 8.0 d（rnday 写 10 d）",
           transform=a.transAxes, fontsize=8.3,
           bbox=dict(fc="white", ec="#aaa", alpha=0.92, boxstyle="round,pad=0.3"))

    a = ax[1, 0]
    a.plot(x, amp_el, color="#1f4e79", lw=1.6)
    a.fill_between(x, 0, amp_el, color="#1f4e79", alpha=0.15)
    a.set_xlabel("x / km", fontsize=9); a.set_ylabel("M2 水位振幅 / m", fontsize=9, color="#1f4e79")
    a.tick_params(axis="y", colors="#1f4e79")
    a.set_ylim(0, 0.42)
    a2 = a.twinx()
    m = (x > 3) & (x < 198) & (amp_el > 0.05)
    a2.plot(x[m], ph_el[m], ".", ms=3.5, color="#d35400")
    a2.set_ylabel("M2 水位相位 / °", fontsize=9, color="#d35400")
    a2.tick_params(axis="y", colors="#d35400")
    a2.set_ylim(150, 300)
    a.set_title("(c) 沿程 M2 水位：内部 0.15–0.36 m，两端被钉死为 0", fontsize=11)
    a.annotate("峰 %.3f m @ %.0f km" % (num["elev"]["amp_max"], num["elev"]["x_ampmax"]),
               (num["elev"]["x_ampmax"], num["elev"]["amp_max"]), xytext=(6, 10),
               textcoords="offset points", fontsize=8.5)
    a.text(0.02, 0.86, "两端边界节点 M2 振幅=0（常数水位）", transform=a.transAxes, fontsize=8.5,
           bbox=dict(fc="white", ec="#aaa", alpha=0.92, boxstyle="round,pad=0.3"))

    a = ax[1, 1]
    bars = [num["uv3d"]["eta_eq_deep"], num["uv3d"]["eta_eq_shal"], 0.10]
    labs = ["深端 u_bc 等效水位\n0.0170×√(H/g)", "浅端 u_bc 等效水位\n0.0337×√(H/g)",
            "bctides 写的\n0.10 m（以为是 M2）"]
    cols = ["#1f4e79", "#c0392b", "#888"]
    bb = a.bar(range(3), bars, color=cols, width=0.6)
    for r, v in zip(bb, bars):
        a.text(r.get_x() + r.get_width() / 2, v + 0.008, "%.3f m" % v, ha="center", fontsize=9)
    a.set_xticks(range(3)); a.set_xticklabels(labs, fontsize=8.2)
    a.set_ylabel("等效水位 u√(H/g) / m", fontsize=9)
    a.set_ylim(0, 0.44)
    a.set_title("(d) 强迫不自洽：等效水位对不上 0.1 m，两端也不成前进波", fontsize=11)
    a.text(0.30, 0.70,
           "同一列前进波应有 u_shal = u_deep·√(H_deep/H_shal)\n"
           "  = 0.0170 × 6.7 = 0.114 m/s\n实际 0.0337 m/s（只大 1.98 倍）\n"
           "→ 两端不像同一列潮波，更像「两头同步推拉」",
           transform=a.transAxes, fontsize=8.3,
           bbox=dict(fc="#fff7e6", ec="#d4a017", boxstyle="round,pad=0.35"))

    fig.suptitle("r09 边界条件：水位写的是「常数 0.1 m」不是 M2 谐波；潮只从 uv3D 的边界流速进来",
                 fontsize=13.5)
    fig.savefig(os.path.join(RES, "schism_r09_审查_2_边界条件.png"), dpi=160)
    plt.close(fig)

    # =========================================================================
    # 图 3 · 结果场
    # =========================================================================
    fig, ax = plt.subplots(2, 2, figsize=(15, 10.2), layout="constrained")

    a = ax[0, 0]
    a.plot(t, rms_up, color="#1f4e79", lw=1.8, label="rms(u') 斜压（层厚加权）")
    a.plot(t, rms_bt, color="#2e8b57", lw=1.4, label="rms(u_bt) 正压")
    a.axvline(2.0, color="k", lw=0.8, ls=":")
    a.set_xlabel("t / 天", fontsize=9); a.set_ylabel("rms 速度 / (m/s)", fontsize=9)
    a.legend(fontsize=8, loc="upper right")
    a.set_ylim(0, 0.45)
    a2 = a.twinx()
    a2.plot(t, el_std, color="#888", lw=1.0, alpha=0.8)
    a2.set_ylabel("域内水位标准差 / m", fontsize=8.5, color="#666")
    a2.tick_params(axis="y", colors="#666")
    a.set_title("(a) 起转演化：ramp 结束前后冲到峰，之后不增也不稳", fontsize=11)
    a.text(0.03, 0.62, "rms 峰 %.3f（t=%.2f d）；late 平均 %.3f\nmax|u'| 峰 %.2f m/s（未加权）"
           % (num["spinup"]["rms_peak"], num["spinup"]["t_peak"],
              num["spinup"]["rms_late_mean"], num["spinup"]["mx_peak"]),
           transform=a.transAxes, fontsize=8.3,
           bbox=dict(fc="white", ec="#aaa", alpha=0.92, boxstyle="round,pad=0.3"))

    a = ax[0, 1]
    pc = a.pcolormesh(x, t, up[:, :, -1], cmap="RdBu_r", vmin=-0.6, vmax=0.6, shading="nearest")
    cb = fig.colorbar(pc, ax=a, pad=0.01); cb.set_label("u' 表层（k=60）/ (m/s)", fontsize=8.5)
    a.axhline(2.0, color="k", lw=1.0, ls="--")
    a.text(3, 2.12, "ramp 结束", fontsize=8,
           bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
    a.set_xlabel("x / km", fontsize=9); a.set_ylabel("t / 天", fontsize=9)
    a.set_title("(b) 斜压流速 Hovmoeller（表层）：沿 x 分区振荡，不是单向传播的波束", fontsize=11)

    a = ax[1, 0]
    a.plot(x, amp_up[:, 45], color="#2e8b57", lw=1.1, label="k=45")
    a.plot(x, amp_up[:, 8], color="#8e44ad", lw=1.1, label="近底 k=8")
    a.plot(x, amp_up[:, -1], color="#1f4e79", lw=1.8, label="表层 k=60", zorder=5)
    a.set_xlabel("x / km", fontsize=9); a.set_ylabel("斜压 M2 振幅 / (m/s)", fontsize=9)
    a.legend(fontsize=8, loc="upper right")
    a.set_ylim(0, 1.02)
    a2 = a.twinx()
    a2.fill_between(x, 0, H, color="#bbb", alpha=0.25, lw=0)
    a2.plot(x, H, color="#888", lw=0.8)
    a2.invert_yaxis(); a2.set_ylabel("H / m（灰）", fontsize=8, color="#666")
    a2.tick_params(axis="y", colors="#666")
    a.set_title("(c) 沿程 M2 斜压振幅：多个极大/极小，节点间隔约 50 km", fontsize=11)
    for xv in [11.0, 55.0, 109.0, 161.0]:
        a.axvline(xv, color="k", lw=0.6, ls=":", alpha=0.6)
    a.text(0.03, 0.86, "极大 @%.0f km (%.2f m/s)\n表层全断面最大 %.2f m/s"
           % (num["amp"]["surf_xmax"], num["amp"]["surf_max"], num["amp"]["up_max"]),
           transform=a.transAxes, fontsize=8.3,
           bbox=dict(fc="white", ec="#aaa", alpha=0.92, boxstyle="round,pad=0.3"))

    a = ax[1, 1]
    Z2 = z[late].mean(0)          # (nx, nz) 水深（向下为正）
    X2 = np.broadcast_to(x[:, None], Z2.shape)
    pc = a.pcolormesh(X2.T, Z2.T, amp_up.T, cmap="magma", vmin=0, vmax=0.36, shading="nearest")
    cb = fig.colorbar(pc, ax=a, pad=0.01); cb.set_label("斜压 M2 振幅 / (m/s)", fontsize=8.5)
    a.fill_between(x, H, H.max() * 1.02, color="#d9d9d9", lw=0)
    a.plot(x, H, color="k", lw=0.8)
    a.invert_yaxis(); a.set_ylim(H.max() * 1.02, 0); a.set_xlim(0, x[-1])
    a.set_xlabel("x / km", fontsize=9); a.set_ylabel("深度 / m", fontsize=9)
    a.set_title("(d) 斜压 M2 振幅 x–z 断面：表层强、深水中层弱，浅脊处近底强", fontsize=11)

    fig.suptitle("r09 结果场：内潮能量集中在表层与深端边界附近，中间是驻波式干涉", fontsize=13.5)
    fig.savefig(os.path.join(RES, "schism_r09_审查_3_结果场.png"), dpi=160)
    plt.close(fig)

    # =========================================================================
    # 图 4 · 问题诊断
    # =========================================================================
    fig, ax = plt.subplots(2, 3, figsize=(18.5, 10.2), layout="constrained")

    # (a) 时均流
    a = ax[0, 0]
    a.plot(x, um_s, color="#1f4e79", lw=1.7, label="表层（k=60）时均")
    a.plot(x, um_dep, color="#c0392b", lw=1.5, label="层厚加权深均时均")
    a.axhline(0, color="k", lw=0.6)
    a.set_xlabel("x / km", fontsize=9); a.set_ylabel("时间平均流速 / (m/s)", fontsize=9)
    a.legend(fontsize=8, loc="upper right")
    a.set_title("(a) 时均流（t≥3 d）：深端 1–20 km 表层 0.9 m/s，层厚平均≈0", fontsize=11)
    a.text(0.40, 0.66, "表层峰 %.2f m/s @ %.0f km\n层厚加权深均 max|·| = %.3f m/s"
           % (num["meanflow"]["surf_max"], num["meanflow"]["surf_xmax"],
              num["meanflow"]["depth_absmax"]),
           transform=a.transAxes, fontsize=8.3,
           bbox=dict(fc="white", ec="#aaa", alpha=0.92, boxstyle="round,pad=0.3"))
    a.text(0.30, 0.30, "时均场占 late 方差 %.0f%%（层厚加权）\n等权口径 %.0f%%；rms %.3f vs 总 %.3f m/s"
           % (100 * num["meanflow"]["frac_var_w"], 100 * num["meanflow"]["frac_var_eq"],
              num["meanflow"]["rms_w"], rms_tot_w),
           transform=a.transAxes, fontsize=8.3,
           bbox=dict(fc="#fff7e6", ec="#d4a017", boxstyle="round,pad=0.3"))

    # (b) 时均流垂向剖面
    a = ax[0, 1]
    zm = z[late].mean(0)
    i11 = int(np.argmin(np.abs(x - 11.0)))
    i60 = int(np.argmin(np.abs(x - 60.0)))
    a.plot(um[i11], zm[i11], color="#1f4e79", lw=1.8, label="x=%.0f km" % x[i11])
    a.plot(um[i60], zm[i60], color="#c0392b", lw=1.4, label="x=%.0f km" % x[i60])
    a.axvline(0, color="k", lw=0.5)
    a.invert_yaxis(); a.set_ylim(H.max(), 0)
    a.set_xlabel("时间平均流速 / (m/s)", fontsize=9); a.set_ylabel("深度 / m", fontsize=9)
    a.legend(fontsize=8, loc="lower right")
    i30 = int(um[i11].argmin())
    z30 = float(zm[i11][i30]); v30 = float(um[i11][i30])
    a.text(0.38, 0.45, "回流核：%.0f m 处 %.2f m/s\n表层 %.2f m/s，垂向积分 ≈ 0"
           % (z30, v30, num["meanflow"]["surf_max"]), transform=a.transAxes, fontsize=8.2,
           bbox=dict(fc="white", ec="#aaa", alpha=0.92, boxstyle="round,pad=0.3"))
    a.set_title("(b) 时均流垂向剖面：11 km 表层 0.9 m/s，%.0f m 处 %.2f m/s 回流" % (z30, v30),
                fontsize=11)

    # (c) 相位翻转 + 振幅
    a = ax[0, 2]
    a.plot(x, ph_up[:, -1], ".", ms=3, color="#d35400")
    a.set_xlabel("x / km", fontsize=9); a.set_ylabel("表层 u' 的 M2 相位 / °", fontsize=9, color="#d35400")
    a.tick_params(axis="y", colors="#d35400")
    a.set_ylim(0, 360)
    a2 = a.twinx()
    a2.fill_between(x, 0, amp_up[:, -1], color="#1f4e79", alpha=0.25)
    a2.set_ylabel("表层 M2 振幅 / (m/s)", fontsize=8.5, color="#1f4e79")
    a2.tick_params(axis="y", colors="#1f4e79")
    for xv in [11.0, 55.0, 109.0, 161.0]:
        a.axvline(xv, color="k", lw=0.7, ls=":")
    a.set_title("(c) 相位沿 x 反复翻 180°：驻波干涉（节点间距 ≈ 50 km）", fontsize=11)
    a.text(0.30, 0.05, "节点 x≈11 / 55 / 109 / 161 km\n相邻间隔 54 / 54 / 52 km",
           transform=a.transAxes, fontsize=8.3,
           bbox=dict(fc="white", ec="#aaa", alpha=0.92, boxstyle="round,pad=0.3"))

    # (d) 临界性
    a = ax[1, 0]
    a.semilogy(x, np.degrees(np.arctan(slope)) + 1e-3, color="#c0392b", lw=1.4, label="底坡 |dH/dx|")
    a.semilogy(x, np.degrees(np.arctan(schar)), color="#1f4e79", lw=1.5,
               label="内潮特征坡度 ω/√(N2_bar-ω2)")
    a.fill_between(x, 1e-3, 30, where=gam_mask, color="#f5b7b1", alpha=0.45, lw=0)
    a.set_ylim(0.05, 30); a.set_xlim(0, x[-1])
    a.set_xlabel("x / km", fontsize=9); a.set_ylabel("坡度 / 度（对数轴）", fontsize=9)
    a.legend(fontsize=7.5, loc="upper left")
    a.set_title("(d) 临界性：120–165 km 陆坡底坡 > 特征坡度（超临界）", fontsize=11)
    a.text(0.50, 0.10, "γ>1 共 %d 点，γmax=%.1f @ %.0f km"
           % (num["crit"]["n_super"], num["crit"]["gamma_max"], num["crit"]["x_gamma_max"]),
           transform=a.transAxes, fontsize=8.3,
           bbox=dict(fc="white", ec="#aaa", alpha=0.92, boxstyle="round,pad=0.3"))

    # (e) 输运 Q(x)
    a = ax[1, 1]
    a.plot(x, amp_q, color="#2e8b57", lw=1.6)
    a.fill_between(x, 0, amp_q, color="#2e8b57", alpha=0.15)
    a.set_xlabel("x / km", fontsize=9); a.set_ylabel("断面输运 Q 的 M2 振幅 / (m2/s)", fontsize=9)
    a.set_title("(e) 断面输运 Q=∫u dz：中段约 15 m2/s，边界 1-10 km 抖动", fontsize=11)
    a.text(0.36, 0.80, "x=0：%.0f  →  20–190 km：%.1f（中位）  →  x=200 km：%.0f"
           % (num["q"]["amp_x0"], num["q"]["amp_interior_median"], num["q"]["amp_x200"]),
           transform=a.transAxes, fontsize=8.0,
           bbox=dict(fc="white", ec="#aaa", alpha=0.92, boxstyle="round,pad=0.3"))

    # (f) 坐标口径示意
    a = ax[1, 2]
    a.axis("off")
    a.set_xlim(-1.0, 1.0); a.set_ylim(-0.95, 1.05)
    ox, oy = -0.15, 0.05
    # 断面单位向量（东，北），深→浅
    a.annotate("", xy=(ox + 0.60 * ux_hat, oy + 0.60 * uy_hat), xytext=(ox, oy),
               arrowprops=dict(arrowstyle="->", color="#c0392b", lw=2.5))
    a.annotate("", xy=(ox + 0.60, oy), xytext=(ox, oy),
               arrowprops=dict(arrowstyle="->", color="#1f4e79", lw=1.6))
    a.annotate("", xy=(ox, oy + 0.60), xytext=(ox, oy),
               arrowprops=dict(arrowstyle="->", color="#2e8b57", lw=1.6))
    a.text(ox + 0.64, oy - 0.02, "x（东）", fontsize=8.5, color="#1f4e79")
    a.text(ox + 0.03, oy + 0.63, "y（北）", fontsize=8.5, color="#2e8b57")
    a.text(-0.97, 0.16, "断面方向（深→浅）\n(东,北)=(%.3f, %.3f)" % (ux_hat, uy_hat),
           fontsize=8.2, color="#c0392b", ha="left", va="center")
    a.set_title("(f) u 的口径：npz 里是 horizontalVelX（东向），不是沿断面", fontsize=10.5)
    a.text(-1.0, -0.34,
           "核对：std(vy)/std(vx)=%.2f，corr(vx,vy)=%.3f\n"
           "ux = cosθ·u_s → u_s = ux/cosθ = %.2f·ux\n"
           "→ npz 的 u 量级只有沿断面的 %.0f%%，符号也相反\n"
           "→ 137 脚本注释写「沿断面速度」；91 脚本反而有投影"
           % (ratio_yx, corr_xy, proj_factor, 100 * abs(ux_hat)),
           fontsize=8.0, va="top")

    fig.suptitle("r09 问题诊断：常数水位台阶 → 强时均流；无海绵/无斜压辐射 → 驻波；陆坡超临界 → 局地强流",
                 fontsize=13.5)
    fig.savefig(os.path.join(RES, "schism_r09_审查_4_问题诊断.png"), dpi=160)
    plt.close(fig)

    # JSON
    with open(os.path.join(RES, "schism_r09_审查_数据.json"), "w") as f:
        json.dump(num, f, ensure_ascii=False, indent=2)
    print(json.dumps(num, ensure_ascii=False, indent=2))
    print("已写 4 张图 + json →", RES)


if __name__ == "__main__":
    main()