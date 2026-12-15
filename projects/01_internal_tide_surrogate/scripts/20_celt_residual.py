"""20_celt_residual.py —— 把 CELT 线性解对齐到 SCHISM 时间序列，提取非线性残差

流程：
 1) SCHISM 逐点拟合 M2 复振幅  U_s = A - iB   （u(t)=Re[U_s e^{iωt}]）
 2) CELT 复振幅 U_c 插值到 SCHISM 的 (x,σ) 网格
 3) 求单一复标定因子 α = <U_c,U_s>/<U_c,U_c>，吸收整体振幅比与相位差
 4) 残差 R = U_s - α U_c，考察其能量占比与空间分布（近底 / 陡坡）
"""
import os, json
import numpy as np
from scipy.interpolate import interp1d

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASE = "r01"
N2FILE = "R01_results.npz"
OMEGA_DAY = 2 * np.pi / (12.4206 / 24.0)


def load_celt(name):
    r = np.load(os.path.join(PROJ, "..", "R_results", name))
    return r["u"], r["x_out"], r["z_out"], r["H_profile"]


def celt_to_grid(uc, xc, zc, xq, zq):
    """CELT (x,z 正深度, 复数) → 目标 (x, 负深度) 网格，逐列插值，避开海底以下 NaN"""
    nxq, nzq = zq.shape
    out = np.full((nxq, nzq), np.nan + 1j * np.nan, dtype=complex)
    order = np.argsort(xc)
    xc, uc = xc[order], uc[order, :]
    for i in range(nxq):
        j = np.clip(np.searchsorted(xc, xq[i]), 1, len(xc) - 1)
        j0, j1 = j - 1, j
        w = (xq[i] - xc[j0]) / (xc[j1] - xc[j0] + 1e-9)
        cr = (1 - w) * uc[j0, :].real + w * uc[j1, :].real
        ci = (1 - w) * uc[j0, :].imag + w * uc[j1, :].imag
        ok = np.isfinite(cr) & np.isfinite(ci)
        if ok.sum() < 5:
            continue
        dep = -zq[i]
        out[i] = (np.interp(dep, zc[ok], cr[ok]) +
                  1j * np.interp(dep, zc[ok], ci[ok]))
    return out


def main():
    d = np.load(os.path.join(PROJ, "data/ml/schism_2dv_%s.npz" % CASE))
    u = d["u"].astype(float); t = d["t"].astype(float)
    z = d["z"].astype(float)[0]; H = d["H"].astype(float); xkm = d["x_km"].astype(float)
    T, NX, NZ = u.shape

    # --- 1) SCHISM M2 复振幅 ---
    X = np.stack([np.cos(OMEGA_DAY * t), np.sin(OMEGA_DAY * t)], 1)
    co, *_ = np.linalg.lstsq(X, u.reshape(T, -1), rcond=None)
    Us = (co[0] - 1j * co[1]).reshape(NX, NZ)          # u = Re[(A-iB) e^{iwt}]

    # --- 2) CELT 插值到同一网格 ---
    uc, xc, zc, _ = load_celt(N2FILE)
    Uc = celt_to_grid(uc, xc, zc, xkm * 1000.0, z)

    m = np.isfinite(Uc) & np.isfinite(Us)
    print("有效点 %d / %d (%.1f%%)" % (m.sum(), m.size, 100 * m.mean()))

    # --- 3) 复标定因子 ---
    a = np.sum(np.conj(Uc[m]) * Us[m]) / np.sum(np.abs(Uc[m]) ** 2)
    print("α = %.3f ∠ %.1f°   (|α|=振幅比, 相位=时移)" % (abs(a), np.degrees(np.angle(a))))
    Ucf = a * Uc
    R = Us - Ucf

    # --- 4) 残差能量 ---
    e_s = np.sum(np.abs(Us[m]) ** 2); e_r = np.sum(np.abs(R[m]) ** 2)
    print("SCHISM 能量 %.4e | 残差能量 %.4e | 残差占比 %.1f%%"
          % (e_s, e_r, 100 * np.sqrt(e_r / e_s)))
    # 分深度层
    for lo, hi in [(0, 10), (10, 30), (30, 50), (50, 61)]:
        mm = m[:, lo:hi]
        if mm.sum():
            r = np.sqrt(np.sum(np.abs(R[:, lo:hi][mm]) ** 2) / np.sum(np.abs(Us[:, lo:hi][mm]) ** 2))
            print("  层 %2d–%2d（%s）：残差占比 %.1f%%"
                  % (lo, hi, "近底" if lo == 0 else ("表层" if hi == 61 else "中层"), 100 * r))

    # 分断面位置（陡缓）
    w = 2 * np.pi / (12.42 * 3600); N0 = 0.00178
    f0 = 2 * 7.2921e-5 * np.sin(np.radians(20.0))
    alpha = np.sqrt((w ** 2 - f0 ** 2) / (N0 ** 2 - w ** 2))
    g = np.abs(np.gradient(H, xkm * 1000.0)) / alpha
    rs = np.sqrt(np.sum(np.abs(R) ** 2, 1) / np.sum(np.abs(Us) ** 2, 1))
    rs = np.where(np.isfinite(rs), rs, np.nan)
    print("\nγ 分箱下的残差占比：")
    for lo, hi in [(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.2)]:
        mm = (g >= lo) & (g < hi) & np.isfinite(rs)
        if mm.sum() > 3:
            print("  γ %.1f–%.1f  n=%3d  残差占比 %.1f%%" % (lo, hi, mm.sum(), 100 * np.nanmean(rs[mm])))

    json.dump(dict(alpha_abs=float(abs(a)), alpha_phase_deg=float(np.degrees(np.angle(a))),
                   resid_frac=float(np.sqrt(e_r / e_s)), n_valid=int(m.sum())),
              open(os.path.join(PROJ, "results/celt_align_%s.json" % CASE), "w"), indent=1)

    # ---------------- 图 ----------------
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.6), sharey=True)
    X2, D2 = np.meshgrid(xkm, z[:, 0])
    vmax = np.nanpercentile(np.abs(Us), 99)
    for k, (F, ttl) in enumerate([(np.abs(Us), "SCHISM 真值 |U_M2|"),
                                  (np.abs(Ucf), "CELT 线性解 |αU_c|"),
                                  (np.abs(R), "非线性残差 |U_s−αU_c|"),
                                  (np.abs(R) / (np.abs(Us) + 1e-9), "残差/真值")]):
        cm = plt.get_cmap("RdBu_r" if k == 2 else "magma").copy(); cm.set_bad("0.85")
        vm = vmax if k < 3 else 1.0
        pc = ax[k].pcolormesh(X2, D2, F.T, cmap=cm, shading="nearest", vmin=0, vmax=vm)
        ax[k].plot(xkm, H, "w-", lw=.8); ax[k].set_title(ttl, fontsize=10)
        ax[k].set_xlabel("x / km"); ax[k].set_ylim(3900, 0)
        fig.colorbar(pc, ax=ax[k], orientation="horizontal", pad=.16, fraction=.05)
    ax[0].set_ylabel("深度 / m")
    plt.tight_layout()
    out = os.path.join(PROJ, "results/celt_align_%s.png" % CASE)
    plt.savefig(out, dpi=160); print("→", out)


if __name__ == "__main__":
    main()
