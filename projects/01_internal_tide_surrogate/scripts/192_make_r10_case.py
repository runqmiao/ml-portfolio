#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""192_make_r10_case.py —— 从 r09 的几何/层结出发，生成物理上自洽的 schism_2dv_r10 算例。

r09 的病（docs/12）：iettype=2（常数水位）、两端硬钉水位+流速、无海绵、无入射模态、
u_bc 垂向均匀、uv3D 只给 8 天…… → 驻波腔 + 时均流。
r10 只改边界强迫，地形 / σ 网格 / 初值层结 / 底摩擦 / 扩散 全部沿用 r09：

  iettype = 3        两端 M2 谐波水位（复振幅来自 1D 线性正压 BVP，两端自洽）
  ifltype = -4       3D 辐射 nudging：uv3D.th.nc 给目标流速（inflow 权重 vobc1=0.8，outflow vobc2=0.1）
  深端 uv3D(z,t) = 正压潮 u_bt(t) + mode-1 内潮 u1(z)·cos(ωt)   ← mode-1 从深水区入射
  浅端 uv3D(t)   = 正压潮 u_bt(t)（达标量：u = √(g/H)·η，和 1D 解一致）
  ncor = 0          2DV 单排单元，f 没有动力学自由度（与 r09 同）
  nspool = ihfskip = 720 → 1 h 一帧，10 天 240 帧
  dramp = 2 d，rnday = 10 d，uv3D 给到 10.5 d（r09 只给 8 d → 第 8 天 ABORT）

mode-1 特征函数：ts.ic 的 T(S=34.8) → UNESCO1980 密度 → N²(z) → Sturm–Liouville
   W'' + (N²-ω²)/c² W = 0, W(0)=W(-H0)=0     （W 是等密度面位移形状，W' 是 u 的形状）
振幅标定：深端 |u1|max = 0.15 m/s（≈ CELT r09 深端 |u|max=0.152 m/s）→ 位移振幅 A，能通量 F。

运行（需要 netCDF4）：
  /Users/miaorunqiao/anaconda3/envs/pyschism/bin/python 192_make_r10_case.py
"""
import os, json, shutil
import numpy as np
from scipy.linalg import eigh
from netCDF4 import Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
NEW = os.environ.get("CELT_DATA_ROOT",
                     "/Users/miaorunqiao/mrq/mrqq/haixing/Linear_Internal_Wave_model/new/celt-residual-nn")
SRC = os.path.join(NEW, "schism_2dv_r09")
DST = os.path.join(NEW, "schism_2dv_r10")

M2 = 1.405189028e-4        # rad/s
G = 9.81
RHO0 = 1000.0
U1_MAX = 0.15              # 深端 mode-1 的最大 |u| (m/s)
ETA_DEEP = 0.30             # 深端 M2 水位振幅 (m)，相位定义成 0
RNDAY, DT = 10.0, 5.0
NSPOOL = 720               # 1 h / 帧
UV_DT, UV_DAYS = 1800.0, 10.5


# ------------------------------------------------------------------ 读 r09 几何 / 层结
def read_hgrid(path):
    L = open(path).read().split("\n")
    ne, np_ = (int(v) for v in L[1].split()[:2])
    nx = np_ // 2
    rows = [L[2 + i].split() for i in range(np_)]
    lon = np.array([float(r[1]) for r in rows])
    lat = np.array([float(r[2]) for r in rows])
    H = np.array([float(r[3]) for r in rows])
    return ne, np_, lon, lat, H


def xkm(lon, lat, nx):
    dl = np.diff(lon[:nx]) * np.pi / 180 * np.cos(np.radians(0.5 * (lat[1:nx] + lat[:nx - 1]))) * 6371.0
    dn = np.diff(lat[:nx]) * np.pi / 180 * 6371.0
    return np.concatenate([[0], np.cumsum(np.hypot(dl, dn))])


def read_vgrid_sigma(path):
    L = open(path).read().split("\n")
    i = [k for k, l in enumerate(L) if "S levels" in l][0]
    n = int(L[1].split()[0])
    sig = np.array([float(L[i + 2 + k].split()[1]) for k in range(n)])
    return sig


def read_ts_ic(path):
    L = open(path).read().split("\n")
    n = int(L[0].split()[0])
    rows = [l.split() for l in L[1:1 + n]]
    z = np.array([float(r[1]) for r in rows])
    T = np.array([float(r[2]) for r in rows])
    S = np.array([float(r[3]) for r in rows])
    dep = -z
    o = np.argsort(dep)
    return dep[o], T[o], S[o]


def unesco_rho(T, S):
    """UNESCO 1980 EOS，压力项取 0（与 param.nml ieos_pres=0 一致）。"""
    T = np.asarray(T, float); S = np.asarray(S, float)
    rw = (999.842594 + 6.793952e-2 * T - 9.095290e-3 * T ** 2 + 1.001685e-4 * T ** 3
          - 1.120083e-6 * T ** 4 + 6.536332e-9 * T ** 5)
    a = 0.824493 - 4.0899e-3 * T + 7.6438e-5 * T ** 2 - 8.2467e-7 * T ** 3 + 5.3875e-9 * T ** 4
    b = -5.72466e-3 + 1.0227e-4 * T - 1.6546e-6 * T ** 2
    return rw + a * S + b * S ** 1.5 + 4.8314e-4 * S ** 2


# ------------------------------------------------------------------ mode-1 特征值
def mode1(zmid, N2mid, H0, omega=M2, dz=2.0):
    """W'' + (N²-ω²)/c² W = 0, W(-H0)=W(0)=0。返回 (z, W, W', c1, ∫W'^2 dz)。"""
    M = int(round(H0 / dz))
    zg = np.linspace(-H0, 0.0, M + 1)
    N2i = np.interp(zg[1:-1], zmid, N2mid)
    w = N2i - omega ** 2
    assert w.min() > 0, "N²<ω² 出现：%g" % w.min()
    n = M - 1
    A = np.diag(np.full(n, 2.0 / dz ** 2)) + np.diag(np.full(n - 1, -1.0 / dz ** 2), 1) \
        + np.diag(np.full(n - 1, -1.0 / dz ** 2), -1)
    mu, vec = eigh(A, np.diag(w))
    c1 = 1.0 / np.sqrt(mu[0])
    W = vec[:, 0]
    if W.max() < -W.min():
        W = -W
    W = W / W.max()
    Wf = np.concatenate([[0.0], W, [0.0]])
    Wp = np.gradient(Wf, dz)                  # dW/dz，z 向上；W'<0 在上层
    iw2 = np.trapezoid(Wp ** 2, zg)
    return zg, Wf, Wp, float(c1), float(iw2), float(np.sqrt(mu[1]) ** -1)


# ------------------------------------------------------------------ 1D 线性正压 BVP
def barotropic_1d(H, x, omega=M2, eta0=ETA_DEEP):
    """(H η')' + (ω²/g) η = 0；η(0)=eta0；浅端辐射 η'=ikη, k=ω/√(gH_L)。
    返回 η̃(x) 复振幅（时间因子 e^{-iωt}）、ũ(x)、诊断量。"""
    N = len(H)
    dx = np.diff(x)
    dxm = np.empty(N)                         # 节点 j 的控制宽度
    dxm[1:-1] = 0.5 * (dx[:-1] + dx[1:])
    dxm[0] = 0.5 * dx[0]
    dxm[-1] = 0.5 * dx[-1]
    Hh = 0.5 * (H[:-1] + H[1:])              # 半节点深度
    q = omega ** 2 / G
    # 未知 η_1..η_{N-1}；方程： aL(η_{j-1}-η_j) + aR(η_{j+1}-η_j) + q·dxm·η_j = 0
    # 通量形式 (Hη')'→ [H_{j+1/2}(η_{j+1}-η_j)/dx_j - H_{j-1/2}(η_j-η_{j-1})/dx_{j-1}] / dxm
    M = np.zeros((N - 1, N - 1), complex)
    rhs = np.zeros(N - 1, complex)
    for j in range(1, N):
        i = j - 1
        aL = Hh[j - 1] / dx[j - 1]            # 已乘控制宽 dxm[j] 的通量系数
        if j < N - 1:
            aR = Hh[j] / dx[j]
            M[i, i] = -(aL + aR) + q * dxm[j]
            if i > 0: M[i, i - 1] = aL
            M[i, i + 1] = aR
        else:                                 # 浅端：η' = i k η（出射波）
            kL = omega / np.sqrt(G * H[-1])
            M[i, i] = -aL + q * dxm[j] + 1j * kL * H[-1]
            if i > 0: M[i, i - 1] = aL
        if j == 1:                            # η_0 已知 → 移到右端
            rhs[i] = -aL * eta0
    eta = np.empty(N, complex)
    eta[0] = eta0
    eta[1:] = np.linalg.solve(M, rhs)

    etad = np.gradient(eta, x)
    # 两端改成 3 点单侧（不等距）差分，避免 np.gradient 端点只有 1 阶
    h0, h1 = x[1] - x[0], x[2] - x[1]
    etad[0] = (-(2 * h1 + h0) / (h1 * (h0 + h1)) * eta[0] + (h0 + h1) / (h0 * h1) * eta[1]
               - h0 / (h1 * (h0 + h1)) * eta[2])
    hl0, hl1 = x[-2] - x[-3], x[-1] - x[-2]
    etad[-1] = (hl0 / (hl1 * (hl0 + hl1)) * eta[-3] - (hl0 + hl1) / (hl0 * hl1) * eta[-2]
                + (2 * hl0 + hl1) / (hl1 * (hl0 + hl1)) * eta[-1])
    u = -1j * G * etad / omega
    return eta, u


# ------------------------------------------------------------------ 主程序
def main():
    os.makedirs(DST, exist_ok=True)

    ne, np_, lon, lat, H = read_hgrid(os.path.join(SRC, "hgrid.gr3"))
    nx = np_ // 2
    Hx = H[:nx]
    x = xkm(lon, lat, nx)
    H0 = float(Hx[0])
    sig = read_vgrid_sigma(os.path.join(SRC, "vgrid.in"))
    dep_ic, T_ic, S_ic = read_ts_ic(os.path.join(SRC, "ts.ic"))

    # 断面走向（深→浅，东→北为正）
    dE = (lon[nx - 1] - lon[0]) * np.cos(np.radians(0.5 * (lat[0] + lat[nx - 1])))
    dN = lat[nx - 1] - lat[0]
    theta = np.arctan2(dN, dE)
    ux_hat, uy_hat = float(np.cos(theta)), float(np.sin(theta))

    # ---- 层结 → N² → mode-1
    rho = unesco_rho(T_ic, S_ic)
    zic = -dep_ic
    zmid = 0.5 * (zic[:-1] + zic[1:])
    N2mid = -G / RHO0 * np.diff(rho) / np.diff(zic)   # N² = -g/ρ dρ/dz（z 向上）
    o = np.argsort(zmid)
    zmid, N2mid = zmid[o], N2mid[o]
    zg, W, Wp, c1, iw2, c2 = mode1(zmid, N2mid, H0)
    A = U1_MAX / (c1 * np.abs(Wp).max())        # 等密度面位移振幅 (m)
    F_flux = 0.5 * RHO0 * c1 ** 3 * A ** 2 * iw2

    # 边界 61 个 σ 层上的 u1（z = σ H0，自底向表）
    z_lev = sig * H0
    u1_lev = c1 * A * np.interp(z_lev, zg, Wp)
    dep_check = float(np.interp(100.0, -zg, W))   # 100 m 处 W 值（对照）

    # ---- 1D 正压 BVP
    eta, ubt = barotropic_1d(Hx, x * 1000.0)   # x 是 km，BVP 用 m
    kL = M2 / np.sqrt(G * Hx[-1])
    diag = dict(
        c1=c1, c2=c2, A=A, U1_max=U1_MAX, flux_kW_per_m=F_flux / 1e3,
        W_at_100m=dep_check,
        eta_deep=dict(amp=float(abs(eta[0])), ph=float(np.degrees(np.angle(eta[0])))),
        eta_shal=dict(amp=float(abs(eta[-1])), ph=float(np.degrees(np.angle(eta[-1])))),
        ubt_deep=dict(amp=float(abs(ubt[0])), ph=float(np.degrees(np.angle(ubt[0]))),
                      re=float(ubt[0].real), im=float(ubt[0].imag)),
        ubt_shal=dict(amp=float(abs(ubt[-1])), ph=float(np.degrees(np.angle(ubt[-1]))),
                      re=float(ubt[-1].real), im=float(ubt[-1].imag)),
        theta_deg=float(np.degrees(theta)), ux_hat=ux_hat, uy_hat=uy_hat,
        N2_min=float(N2mid.min()), omega2=float(M2 ** 2),
        sig_range=[float(sig.min()), float(sig.max())],
        H0=H0, H_shal=float(Hx[-1]),
    )

    # ---- 拷文件（不改的）
    for f in ["hgrid.gr3", "vgrid.in", "ts.ic", "drag.gr3", "diffmin.gr3", "diffmax.gr3",
              "tvd.prop", "pschism"]:
        shutil.copy2(os.path.join(SRC, f), os.path.join(DST, f))
    # 旧 hgrid.ll 是别的断面（250x502）—— r09 里没被读（ncor=0, ntip=0），r10 也不拷，
    # 免得以后有人打开误用；若 ncor=1 才需要 hgrid.ll。

    # ---- param.nml：在 r09 文本上只改 rnday / nspool / ihfskip
    p = open(os.path.join(SRC, "param.nml")).read()
    p = p.replace("rnday = 10.0", "rnday = %.1f" % RNDAY)
    p = p.replace("nspool = 1080", "nspool = %d" % NSPOOL)
    p = p.replace("ihfskip = 1080", "ihfskip = %d" % NSPOOL)
    open(os.path.join(DST, "param.nml"), "w").write(p)

    # ---- bctides.in
    ad, pd = diag["eta_shal"]["amp"], diag["eta_shal"]["ph"]
    line = "\n".join([
        "1-Jan-2020 00:00:00 ! r10: 10 day, M2 only (ff=1, 不做交点订正)",
        "0 1000. ntip",
        "1 nbfr",
        "M2",
        "%.9e 1.0 0.0" % M2,
        "2 nope",
        "2 3 -4 0 0 ! OB1 DEEP end x=0 (H=3536 m): M2 harmonic eta + 3D radiation nudging",
        "M2",
        "%.4f 0.0" % ETA_DEEP,
        "%.4f 0.0" % ETA_DEEP,
        "0.8 0.1",
        "2 3 -4 0 0 ! OB2 SHALLOW end x=201 km (H=79 m): M2 harmonic eta (1D BVP) + nudging",
        "M2",
        "%.4f %.2f" % (ad, pd),
        "%.4f %.2f" % (ad, pd),
        "0.8 0.1",
    ]) + "\n"
    open(os.path.join(DST, "bctides.in"), "w").write(line)

    # ---- uv3D.th.nc
    nt = int(round(UV_DAYS * 86400.0 / UV_DT)) + 1
    tt = np.arange(nt) * UV_DT                          # 秒
    ph = M2 * tt
    ub0 = ubt[0].real * np.cos(ph) + ubt[0].imag * np.sin(ph)   # Re[U e^{-iωt}]
    ubL = ubt[-1].real * np.cos(ph) + ubt[-1].imag * np.sin(ph)
    # 检查：Re[U e^{-iωt}] = Re[(a+ib)(cosθ - i sinθ)] = a cosθ + b sinθ ✓
    us_deep = ub0[:, None] + u1_lev[None, :] * np.cos(ph)[:, None]     # (nt,61)
    us_shal = np.repeat(ubL[:, None], len(sig), axis=1)
    ts = np.zeros((nt, 4, len(sig), 2), dtype="f4")
    ts[:, 0, :, 0] = us_deep * ux_hat; ts[:, 0, :, 1] = us_deep * uy_hat
    ts[:, 1, :, 0] = us_deep * ux_hat; ts[:, 1, :, 1] = us_deep * uy_hat
    ts[:, 2, :, 0] = us_shal * ux_hat; ts[:, 2, :, 1] = us_shal * uy_hat
    ts[:, 3, :, 0] = us_shal * ux_hat; ts[:, 3, :, 1] = us_shal * uy_hat

    with Dataset(os.path.join(DST, "uv3D.th.nc"), "w", format="NETCDF4_CLASSIC") as nc:
        nc.createDimension("nComponents", 2)
        nc.createDimension("nLevels", len(sig))
        nc.createDimension("nOpenBndNodes", 4)
        nc.createDimension("time", nt)
        nc.createDimension("one", 1)
        v = nc.createVariable("time_step", "f4", ("one",)); v[:] = UV_DT
        v = nc.createVariable("time_series", "f4",
                              ("time", "nOpenBndNodes", "nLevels", "nComponents")); v[:] = ts
        v = nc.createVariable("time", "f4", ("time",)); v[:] = tt / 86400.0
    diag["uv3d"] = dict(nt=nt, t_end_days=float(tt[-1] / 86400.0),
                        deep_surf_u0=float(us_deep[0, -1]),
                        deep_bot_u0=float(us_deep[0, 0]),
                        deep_u1_range=[float(u1_lev.min()), float(u1_lev.max())],
                        shal_u_amp=float(abs(ubt[-1])))

    json.dump(diag, open(os.path.join(DST, "design.json"), "w"),
              ensure_ascii=False, indent=2)

    print(json.dumps(diag, ensure_ascii=False, indent=2))
    print("\n写出：", DST)
    print("  bctides.in 的浅端：amp=%.4f m, phase=%.2f°；深端 amp=%.4f m, phase=0"
          % (ad, pd, ETA_DEEP))
    print("  uv3D: %d 条记录, %.1f 天, dt=%.0f s; 深端 u_s(t=0) 表/底 = %.3f / %.3f m/s"
          % (nt, UV_DAYS, UV_DT, us_deep[0, -1], us_deep[0, 0]))
    print("  深端 u1 剖面: max %.3f (表), min %.3f" % (u1_lev.max(), u1_lev.min()))


if __name__ == "__main__":
    main()