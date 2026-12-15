#!/usr/bin/env python3
"""111_real_strat.py —— 用 CMEMS GLORYS 1/12° 季均温盐给每条断面建真实层结

背景
----
现有 SCHISM 2DV 算例共用一个 ts.ic：由 R06 最深一列的 N² 积分成 T(z)，S 恒 34.8。
它按 σ 坐标在整个断面复用，后果是浅水段的"温跃层"被压到水面附近
（H=40 m 时约 0.7 m），陆架上等于没有层结。本脚本用真实季均剖面量化这个偏差。

输出
----
results/real_strat.json     每断面 z/T/S/N2/c1
results/strat_compare.png   当前单一剖面 vs 12 条真实剖面
results/strat_c1.png        c1 与几何
"""
import os, json, glob
import numpy as np
import netCDF4 as nc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "..", "data")
RES = os.path.join(ROOT, "results")

CASES = ["r06gz", "nw8", "r05", "jmnw3", "r02", "r01", "r08", "l13", "r03", "r07", "l8", "l9"]
G, RHO0, ALPHA, BETA = 9.81, 1025.0, 2.0e-4, 7.5e-4


def read_geo(case):
    d = os.path.join(ROOT, "schism_2dv_" + case)
    L = open(os.path.join(d, "hgrid.ll")).read().split("\n")
    nn = int(L[1].split()[0])
    ll = np.array([[float(x) for x in l.split()[1:3]] for l in L[2:2 + nn]])
    L2 = open(os.path.join(d, "hgrid.gr3")).read().split("\n")
    H = np.array([float(l.split()[3]) for l in L2[2:2 + nn]])
    m = len(H) // 2
    return ll[:m, 0], ll[:m, 1], H[:m]


def load_glorys(season="summer"):
    key = "24_6_24_9" if season == "summer" else "24_11_25_1"
    ft = glob.glob(os.path.join(DATA, "cmems_T_%s*.nc" % key))[0]
    fs = glob.glob(os.path.join(DATA, "cmems_S_%s*.nc" % key))[0]
    dt, ds = nc.Dataset(ft), nc.Dataset(fs)
    out = dict(lon=np.array(dt["longitude"][:]), lat=np.array(dt["latitude"][:]),
               depth=np.array(dt["depth"][:]),
               T=np.array(dt["thetao"][:]).mean(axis=0),
               S=np.array(ds["so"][:]).mean(axis=0))
    dt.close(); ds.close()
    return out


def build_index(Gd):
    T = Gd["T"]
    ok = np.isfinite(T[0]) & (np.isfinite(T).sum(axis=0) >= 25)
    ii, jj = np.where(ok)
    return cKDTree(np.column_stack([Gd["lon"][jj], Gd["lat"][ii]])), ii, jj


def sample(Gd, idx, lon, lat, maxdist=0.8):
    tree, ii, jj = idx
    d, k = tree.query([lon, lat])
    if d > maxdist:
        return None
    T = Gd["T"][:, ii[k], jj[k]]
    S = Gd["S"][:, ii[k], jj[k]]
    good = np.isfinite(T) & np.isfinite(S)
    if good.sum() < 20:
        return None
    return Gd["depth"][good], T[good], S[good], float(d)


def n2_of(T, S, z):
    """z 向下为正(m)，返回 N2（1/s²）"""
    z, T, S = map(np.asarray, (z, T, S))
    o = np.argsort(z)
    z, T, S = z[o], T[o], S[o]
    rho = RHO0 * (1 - ALPHA * (T - 10) + BETA * (S - 35))
    return np.maximum(G / RHO0 * np.gradient(rho, z), 1e-9)


def mode1_speed(z, N2, H, dz=10.0):
    """W'' + (N²/c²)W = 0，W(0)=W(H)=0；取最接近 0 的负特征值"""
    o = np.argsort(z)
    zz = np.arange(0, H + 1e-9, dz)
    n2 = np.maximum(np.interp(zz, z[o], N2[o]), 1e-8)
    n = len(zz)
    if n < 6:
        return np.nan
    A = np.zeros((n - 2, n - 2))
    for i in range(n - 2):
        A[i, i] = -2.0 / dz**2 / n2[i + 1]
        if i > 0:
            A[i, i - 1] = 1.0 / dz**2 / n2[i + 1]
        if i < n - 3:
            A[i, i + 1] = 1.0 / dz**2 / n2[i + 1]
    mu = np.real(np.linalg.eigvals(A))
    mu = mu[mu < 0]
    return float(np.sqrt(-1.0 / mu.max())) if mu.size else np.nan


def main():
    Gd = load_glorys("summer")
    GIDX = build_index(Gd)
    Z0 = Gd["depth"]

    # ---- 当前单一剖面 ----
    L = open(os.path.join(ROOT, "schism_2dv_r06gz", "ts.ic")).read().strip().split("\n")[1:]
    p = [l.split() for l in L]
    zc = -np.array([float(x[1]) for x in p])      # 深度向下为正
    Tc = np.array([float(x[2]) for x in p])
    Sc = np.array([float(x[3]) for x in p])
    o = np.argsort(zc)
    zc, Tc, Sc = zc[o], Tc[o], Sc[o]
    N2c = n2_of(Tc, Sc, zc)
    c1_cur = mode1_speed(zc, N2c, zc[-1])
    print("当前单一剖面：c1=%.2f m/s，N²峰 %.2e（N=%.0f cph），S 恒 %.1f" % (
        c1_cur, N2c.max(), np.sqrt(N2c.max()) * 86400 / (2 * np.pi), Sc[0]))

    out = {"current": {"z": zc.tolist(), "T": Tc.tolist(), "S": Sc.tolist(),
                       "N2": N2c.tolist(), "c1": c1_cur}, "cases": {}}

    for case in CASES:
        try:
            lon, lat, H = read_geo(case)
        except FileNotFoundError:
            print("  跳过 %s（无 hgrid.ll）" % case)
            continue
        idx = np.linspace(0, len(lon) - 1, 12).astype(int)
        N2s, Ts, Ss, ds_, zmax_ = [], [], [], [], []
        for k in idx:
            r = sample(Gd, GIDX, lon[k], lat[k])
            if r is None:
                continue
            z_, T_, S_, d_ = r
            # 只在该站自身覆盖到的深度内插值，更深处留 NaN（避免浅站污染深层）
            msk = Z0 <= z_[-1]
            pN = np.full(Z0.shape, np.nan); pT = np.full(Z0.shape, np.nan); pS = np.full(Z0.shape, np.nan)
            pN[msk] = np.interp(Z0[msk], z_, n2_of(T_, S_, z_))
            pT[msk] = np.interp(Z0[msk], z_, T_)
            pS[msk] = np.interp(Z0[msk], z_, S_)
            N2s.append(pN); Ts.append(pT); Ss.append(pS)
            ds_.append(d_)
            zmax_.append(float(z_[-1]))
        if len(N2s) < 3:
            print("  跳过 %s（有效站 %d）" % (case, len(N2s)))
            continue
        def fill_last(a):
            a = np.array(a, dtype=float)
            ok = np.isfinite(a)
            if not ok.any():
                return a
            last = a[ok][-1]
            a[~ok] = last
            return a
        N2m = fill_last(np.nanmedian(N2s, axis=0))
        Tm = fill_last(np.nanmedian(Ts, axis=0))
        Sm = fill_last(np.nanmedian(Ss, axis=0))
        Hm = float(np.median(H))
        c1 = mode1_speed(Z0, N2m, Hm)
        out["cases"][case] = dict(z=Z0.tolist(), T=Tm.tolist(), S=Sm.tolist(), N2=N2m.tolist(),
                                  c1=c1, Hmed=Hm, Hmin=float(H.min()), Hmax=float(H.max()),
                                  nstation=len(N2s), dist_deg=float(np.median(ds_)),
                                  zmax=float(np.median(zmax_)),
                                  Ltot=float(len(lon)))
        print("%-8s 站=%2d 距离=%.2f° H中位=%5.0f  c1=%5.2f  N²峰=%.1e(N=%3.0f cph)  S %.1f–%.1f" % (
            case, len(N2s), np.median(ds_), Hm, c1, N2m.max(),
            np.sqrt(N2m.max()) * 86400 / (2 * np.pi), Sm.min(), Sm.max()))

    with open(os.path.join(RES, "real_strat.json"), "w") as f:
        json.dump(out, f, indent=1)

    # ---- 图 1 ----
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.4))
    for ax, ylim, ttl in [(axes[0], (-1000, 0), "上层 1000 m"),
                          (axes[1], (-4300, -900), "深层 900–4300 m")]:
        ax.semilogx(N2c * 1e4, -zc, "k-", lw=2.8, label="当前单一剖面（S 恒 34.8）", zorder=10)
        for case, d in out["cases"].items():
            zz = np.array(d["z"]); msk = zz <= d["zmax"]
            ax.semilogx(np.array(d["N2"])[msk] * 1e4, -zz[msk], lw=1.2, alpha=0.85, label=case)
        ax.set_xlim(2e-3, 60); ax.set_ylim(*ylim)
        ax.set_xlabel(r"$N^2\ /\ (10^{-4}\ \mathrm{s^{-2}})$")
        ax.set_ylabel("深度 / m")
        ax.set_title(ttl, fontsize=11)
        ax.grid(alpha=.3, which="both")
    axes[0].legend(fontsize=6.4, ncol=2, loc="lower left")
    axes[0].set_title("真实层结（GLORYS 夏季季均）vs 当前单一剖面", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "strat_compare.png"), dpi=170)
    fig.savefig(os.path.join(RES, "strat_compare.pdf"))
    print("saved strat_compare.png")

    # ---- 图 2：现用剖面 vs 真实剖面 的 c1（按断面中位水深排序）----
    if out["cases"]:
        rows = []
        for k, v in out["cases"].items():
            c1n = mode1_speed(zc, N2c, v["Hmed"])
            v["c1_now"] = c1n
            v["ratio"] = v["c1"] / c1n if c1n else np.nan
            rows.append((k, v["Hmed"], v["c1"], c1n))
            print("%-8s H中位=%5.0f  c1真实=%5.2f  c1现用=%5.2f  比值=%.2f" % (
                k, v["Hmed"], v["c1"], c1n, v["ratio"]))
        rows.sort(key=lambda r: r[1])
        names = [r[0] for r in rows]
        y = np.arange(len(rows))
        fig, ax = plt.subplots(figsize=(7.8, 5.0))
        ax.barh(y - 0.2, [r[2] for r in rows], 0.38, label="真实层结（GLORYS）", color="#2b7bba")
        ax.barh(y + 0.2, [r[3] for r in rows], 0.38, label="现用单一剖面", color="#d16a4a")
        for i, r in enumerate(rows):
            ax.text(max(r[2], r[3]) + 0.06, i, "%.2f×" % (r[2] / r[3]), va="center", fontsize=8.5)
        ax.set_yticks(y)
        ax.set_yticklabels(["%s (H中位 %.0f m)" % (r[0], r[1]) for r in rows], fontsize=8.5)
        ax.set_xlabel(r"第一斜压模相速 $c_1$ / (m s$^{-1}$)")
        ax.set_title("同一断面深度下，现用剖面低估了浅陆架的 $c_1$", fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(axis="x", alpha=.3)
        fig.tight_layout()
        fig.savefig(os.path.join(RES, "strat_c1.png"), dpi=170)
        print("saved strat_c1.png")


if __name__ == "__main__":
    main()
