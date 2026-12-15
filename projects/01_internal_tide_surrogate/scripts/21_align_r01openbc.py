# -*- coding: utf-8 -*-
"""21_align_r01openbc.py —— 正确边界算例的稳态诊断 + 与 CELT 复振幅对齐。

用法：
    21_align_r01openbc.py [算例名] [CELT 结果路径]
默认：schism_2dv_r01_openbc 与 ../R_results/R01_results.npz

输出：
    results/align_r01openbc.json
    results/align_r01openbc.png
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
CASE = sys.argv[1] if len(sys.argv) > 1 else "schism_2dv_r01_openbc"
CELT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(PROJ, "..", "R_results", "R01_results.npz")

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

OMEGA = 2 * np.pi / (12.4206 / 24.0)   # M2 rad/day


def harmonic_fit(u, t, omega=OMEGA, tmin=0.0):
    m = t >= tmin
    X = np.stack([np.cos(omega * t[m]), np.sin(omega * t[m]),
                  np.ones(m.sum())], 1)
    co, *_ = np.linalg.lstsq(X, u[m].reshape(m.sum(), -1), rcond=None)
    A = (co[0] - 1j * co[1]).reshape(u.shape[1], u.shape[2])
    fit = (X[:, :2] @ co[:2]).reshape(-1, *u.shape[1:])
    resid = u[m] - fit
    var_u = np.sum(u[m] ** 2)
    var_r = np.sum(resid ** 2)
    return A, 1.0 - var_r / var_u


def main():
    d = np.load(os.path.join(PROJ, "data", "ml", CASE + ".npz"))
    u = d["u"].astype(float); t = d["t"]; H = d["H"]; xkm = d["x_km"]
    T, NX, NZ = u.shape
    print("算例 %s: T=%d nx=%d nz=%d  %.2f–%.2f d" % (CASE, T, NX, NZ, t[0], t[-1]))

    out = {"case": CASE, "T": int(T), "nx": int(NX), "nz": int(NZ),
           "t_range": [float(t[0]), float(t[-1])]}

    # ---- 1) 稳态判定 ----
    ex = {}
    for tmin in [2, 4, 6, 8]:
        if tmin >= t[-1]:
            continue
        A, r2 = harmonic_fit(u, t, tmin=tmin)
        ex[str(tmin)] = round(float(r2), 4)
    out["m2_explained"] = ex
    print("M2 解释率:", ex)

    # 断面平均 |u| 的时间曲线（判断是否还在增长）
    ub = np.sqrt(np.nanmean(u ** 2, axis=(1, 2)))
    out["ub_curve"] = [round(float(x), 4) for x in ub[::max(1, T // 40)]]
    growth = ub[-1] / max(ub[0], 1e-9)
    out["growth_ratio"] = round(float(growth), 2)
    print("|u| 断面平均：首 %.4f 末 %.4f  增长 %.1f 倍" % (ub[0], ub[-1], growth))

    # ---- 2) 相位沿 x ----
    tmin = 8.0 if t[-1] > 8 else (6.0 if t[-1] > 6 else 4.0)
    A, r2 = harmonic_fit(u, t, tmin=tmin)
    Abs = np.abs(A)
    ph = np.angle(A)
    # 取振幅最大的层做相位斜率
    lay = np.nanargmax(np.nanmean(Abs, axis=0))
    ph_l = np.unwrap(ph[:, lay])
    ok = np.isfinite(ph_l) & (Abs[:, lay] > 0.1 * np.nanmax(Abs[:, lay]))
    slope = np.polyfit(xkm[ok], ph_l[ok], 1)[0] if ok.sum() > 10 else np.nan
    wavelen = 2 * np.pi / abs(slope) if slope and abs(slope) > 0 else np.inf
    out["phase"] = {"layer": int(lay), "slope_rad_per_km": float(slope),
                    "wavelength_km": float(wavelen), "tmin": tmin}
    print("相位斜率 %.5f rad/km → 波长 %.0f km" % (slope, wavelen))

    # 振幅包络
    env = np.nanmax(Abs, axis=1)
    ipk = int(np.nanargmax(env))
    out["envelope"] = {"peak_km": float(xkm[ipk]), "peak_amp": float(env[ipk]),
                       "x0": float(env[0]), "xend": float(env[-1])}
    print("振幅包络峰在 %.0f km (%.3f m/s)，两端 %.3f / %.3f"
          % (xkm[ipk], env[ipk], env[0], env[-1]))

    # ---- 3) 与 CELT 对齐 ----
    res = {}
    try:
        r = np.load(CELT)
        uc = r["u"]; xc = r["x_out"]; zc = r["z_out"]
        Uc = np.full((NX, NZ), np.nan + 1j * np.nan, dtype=complex)
        zlast = d["z"][-1]                 # 距底高度，用于定位
        for i in range(NX):
            j = int(np.clip(np.searchsorted(xc, xkm[i] * 1000), 1, len(xc) - 1))
            p = uc[j]; okc = np.isfinite(p)
            if okc.sum() < 5:
                continue
            dep = H[i] - zlast[i]          # 转成正深度
            o = np.argsort(dep)
            Uc[i] = (np.interp(dep[o], zc[okc], p[okc].real, left=np.nan, right=np.nan)
                     + 1j * np.interp(dep[o], zc[okc], p[okc].imag, left=np.nan, right=np.nan))
        mm = np.isfinite(Uc) & np.isfinite(A)
        a = np.sum(np.conj(Uc[mm]) * A[mm]) / np.sum(np.abs(Uc[mm]) ** 2)
        resid = A[mm] - a * Uc[mm]
        frac = np.sqrt(np.sum(np.abs(resid) ** 2) / np.sum(np.abs(A[mm]) ** 2))
        ra = np.abs(A[mm]) - abs(a) * np.abs(Uc[mm])
        cc = np.corrcoef(np.abs(A[mm]), np.abs(Uc[mm]))[0, 1]
        # 垂向结构相关（每 10 列）
        cs = []
        for i in range(0, NX, 10):
            m2 = np.isfinite(Uc[i]) & np.isfinite(A[i])
            if m2.sum() < 10:
                continue
            v1, v2 = np.abs(A[i][m2]), np.abs(Uc[i][m2])
            if v1.std() < 1e-12 or v2.std() < 1e-12:
                continue
            cs.append(np.corrcoef(v1, v2)[0, 1])
        res = {"alpha_abs": float(abs(a)), "alpha_phase_deg": float(np.degrees(np.angle(a))),
               "resid_frac": float(frac),
               "amp_corr": float(cc),
               "amp_nrmse": float(np.sqrt(np.mean(ra ** 2)) / np.sqrt(np.mean(np.abs(A[mm]) ** 2))),
               "vert_corr_median": float(np.nanmedian(cs)) if cs else None,
               "n_valid": int(mm.sum())}
        print("对齐：|α|=%.3f 相位 %.0f°  残差 %.1f%%  振幅相关 %.3f  垂向相关 %.3f"
              % (abs(a), np.degrees(np.angle(a)), 100 * frac, cc,
                 np.nanmedian(cs) if cs else np.nan))
    except Exception as e:
        print("CELT 对齐失败: %s" % e)
        res = {"error": str(e)}
    out["align"] = res

    # ---- 绘图 ----
    zz = (H[:, None] - d["z"][-1])          # 正深度
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    im0 = ax[0].pcolormesh(xkm, zz.T, Abs.T, cmap="magma", shading="auto")
    ax[0].plot(xkm, H, "k-", lw=1.2); ax[0].set_ylim(np.nanmax(H) * 1.02, 0)
    ax[0].set_title("SCHISM |U_M2| (t≥%.0fd, 解释 %.0f%%)" % (tmin, 100 * r2))
    ax[0].set_xlabel("x (km)"); ax[0].set_ylabel("深度 (m)")
    plt.colorbar(im0, ax=ax[0], label="m/s")

    ax[1].plot(t, ub, "-", lw=1.5)
    ax[1].set_xlabel("时间 (d)"); ax[1].set_ylabel("断面平均 |u| (m/s)")
    ax[1].set_title("建立过程（末/首 = %.1f×）" % growth)
    ax[1].grid(alpha=.3)

    if "error" not in res:
        ax[2].loglog(np.abs(Uc[mm]).ravel() + 1e-9, np.abs(A[mm]).ravel() + 1e-9,
                     ".", ms=1, alpha=.3)
        lim = [1e-4, 1]
        ax[2].plot(lim, lim, "w--", lw=1)
        ax[2].set_xlabel("CELT |u| (m/s)"); ax[2].set_ylabel("SCHISM |U_M2| (m/s)")
        ax[2].set_title("振幅散点 α=%.3f 残差 %.0f%%" % (res["alpha_abs"], 100 * res["resid_frac"]))
    else:
        ax[2].text(.5, .5, "align failed", ha="center"); ax[2].axis("off")

    for a_ in ax:
        a_.tick_params(labelsize=8)
    fig.tight_layout()
    os.makedirs(os.path.join(PROJ, "results"), exist_ok=True)
    fig.savefig(os.path.join(PROJ, "results", "align_r01openbc.png"), dpi=150)
    with open(os.path.join(PROJ, "results", "align_r01openbc.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("已写出 results/align_r01openbc.json / .png")


if __name__ == "__main__":
    main()
