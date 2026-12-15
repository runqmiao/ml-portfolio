"""18_criticality_diag.py —— 临界性（criticality ratio）与近底流速/误差的关系诊断

两种 alpha 口径：
  A 常数层结  N = 0.00178 s^-1   （旧版脚本口径，中层强层结值）
  B 近底层结   N²(x) 取近底 100 m 平均，α = sqrt((ω²-f²)/(N²-ω²))（论文 a_final 口径）
判据沿用论文：γ = 底坡 / α；γ<0.8 亚临界，0.8–1.4 近临界，>1.4 超临界。

输出：results/criticality_diag.json, results/criticality_diag.png
"""
import json
import os
import numpy as np
from scipy.interpolate import RegularGridInterpolator

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OMEGA = 2 * np.pi / (12.42 * 3600.0)
N_CONST = 0.00178
LAT = 20.0
F0 = 2 * 7.2921e-5 * np.sin(np.radians(LAT))

# 算例 -> N² 结果文件（l13/l8/l9 没有 N²，只能算口径 A）
N2MAP = {
    "r01": "R01_results.npz", "r02": "R02_results.npz", "r03": "R03_results.npz",
    "r05": "R05_results.npz", "r06gz": "R06_results.npz", "r07": "R07_results.npz",
    "r08": "R08_results.npz", "jmnw3": "R-JMNW3_results.npz", "nw8": "R-NW8_results.npz",
}
CASES = ["r01", "r02", "r03", "r05", "r06gz", "r07", "r08", "jmnw3", "nw8", "l13", "l8", "l9"]


def alpha_of(N):
    N = np.asarray(N, dtype=float)
    out = np.full_like(N, np.nan)
    ok = (N > OMEGA) & (N ** 2 > OMEGA ** 2)
    out[ok] = np.sqrt((OMEGA ** 2 - F0 ** 2) / (N[ok] ** 2 - OMEGA ** 2))
    return out


def bottom_N2(case):
    """近底 100 m 内 N² 平均值（沿 x 逐列）"""
    f = N2MAP.get(case)
    if f is None:
        return None
    p = os.path.join(PROJ, "..", "R_results", f)
    if not os.path.exists(p):
        return None
    r = np.load(p)
    z, Xc = r["z_out"], r["X_km"]
    N2 = np.clip(np.nan_to_num(r["N2_interpolated_values"], nan=0.0), 0.0, None)
    itp = RegularGridInterpolator((z, Xc), N2, bounds_error=False, fill_value=None)
    d = np.load(os.path.join(PROJ, "data/ml/schism_2dv_%s.npz" % case))
    H, x = d["H"], d["x_km"]
    nb = np.empty(len(x))
    for i in range(len(x)):
        dg = np.linspace(max(H[i] - 100.0, 0.0), H[i], 20)
        nb[i] = float(np.mean(itp(np.stack([dg, np.full(20, x[i])], 1))))
    return np.sqrt(np.clip(nb, 1e-12, None))     # 返回 N


def main():
    rows, pooled = {}, {"gamma": [], "ub": [], "case": []}
    for case in CASES:
        p = os.path.join(PROJ, "data/ml/schism_2dv_%s.npz" % case)
        if not os.path.exists(p):
            continue
        d = np.load(p)
        H = d["H"].astype(float)
        x = d["x_km"].astype(float) * 1000.0
        slope = np.abs(np.gradient(H, x))                    # 论文口径：未平滑格点坡度

        aA = alpha_of(np.array([N_CONST]))[0]
        gA = slope / aA

        Nb = bottom_N2(case)
        if Nb is not None:
            aB = alpha_of(Nb)
            gB = slope / aB
            gB = np.where(np.isfinite(gB), gB, np.nan)
        else:
            gB = None

        u = d["u"]
        Ub = np.sqrt((u[:, :, :3] ** 2).mean(axis=(0, 2)))    # 近底 3 层时间 rms
        rows[case] = dict(
            slope_p99=float(np.percentile(slope, 99)), slope_max=float(slope.max()),
            alpha_const=float(aA),
            alpha_bottom_med=float(np.nanmedian(aB)) if Nb is not None else None,
            superA=float((gA > 1.4).mean()), nearA=float(((gA >= 0.8) & (gA <= 1.4)).mean()),
            gammaA_p99=float(np.percentile(gA, 99)), gammaA_max=float(gA.max()),
            superB=float(np.nanmean(gB > 1.4)) if gB is not None else None,
            nearB=float(np.nanmean((gB >= 0.8) & (gB <= 1.4))) if gB is not None else None,
            gammaB_max=float(np.nanmax(gB)) if gB is not None else None,
        )
        pooled["gamma"].append(gA)
        pooled["ub"].append(Ub / np.median(Ub))
        pooled["case"].append(np.full(gA.size, case))

    g = np.concatenate(pooled["gamma"])
    ub = np.concatenate(pooled["ub"])
    cs = np.concatenate(pooled["case"])

    bins = [(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.0), (1.0, 1.4), (1.4, 2.0), (2.0, 99)]
    binned = []
    for a, b in bins:
        m = (g >= a) & (g < b)
        if m.sum() > 5:
            binned.append(dict(lo=a, hi=b, n=int(m.sum()), ub_mean=float(ub[m].mean()),
                               share=float(m.mean())))

    summary = dict(
        n_profile_cases=len(rows), n_points=int(g.size),
        corr_gamma_ub=float(np.corrcoef(g, ub)[0, 1]),
        cases=rows, binned=binned,
    )
    with open(os.path.join(PROJ, "results/criticality_diag.json"), "w") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)

    # ---------------- 图 ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # (a) 两种 alpha 口径下的 gamma 累积分布（有 N² 的断面）
    names = [c for c in rows if rows[c]["superB"] is not None]
    for i, c in enumerate(names):
        d = np.load(os.path.join(PROJ, "data/ml/schism_2dv_%s.npz" % c))
        H = d["H"].astype(float); x = d["x_km"].astype(float) * 1000.0
        s = np.abs(np.gradient(H, x))
        gA = s / rows[c]["alpha_const"]
        gB = s / rows[c]["alpha_bottom_med"]
        ax[0].plot(np.sort(gA), np.linspace(0, 100, gA.size), lw=1.2, alpha=.75)
        ax[0].plot(np.sort(gB), np.linspace(0, 100, gB.size), lw=1.2, ls="--", alpha=.75)
    ax[0].axvline(0.8, color="0.4", ls=":"); ax[0].axvline(1.4, color="k", ls=":")
    ax[0].set_xlim(0, 3); ax[0].set_xlabel("临界性 γ = 底坡 / α")
    ax[0].set_ylabel("累积占比 (%)")
    ax[0].set_title("实线：N=0.00178（旧口径）\n虚线：近底 N²（论文口径）")
    ax[0].grid(alpha=.3)
    ax[0].text(0.82, 8, "0.8", fontsize=8); ax[0].text(1.42, 8, "1.4 超临界", fontsize=8)

    # (b) gamma 分箱 vs 归一化近底流速
    cen = np.arange(len(binned))
    ax[1].bar(cen, [b["ub_mean"] for b in binned], width=.65,
              color=["#4c78a8" if not (b["lo"] >= .8 and b["hi"] <= 1.4) else "#d1495b" for b in binned],
              edgecolor="k", lw=.4)
    for i, b in enumerate(binned):
        ax[1].text(i, b["ub_mean"] + .04, "n=%d" % b["n"], ha="center", fontsize=7)
    ax[1].set_xticks(cen)
    ax[1].set_xticklabels(["%g–%g" % (b["lo"], b["hi"]) if b["hi"] < 10 else "%g+" % b["lo"] for b in binned], fontsize=7.5)
    ax[1].set_xlim(-.6, len(binned) - .4)
    ax[1].axhline(1.0, color="0.5", ls="--", lw=.8)
    ax[1].set_xlabel("临界性 γ 区间（红=近临界 0.8–1.4）")
    ax[1].set_ylabel("近底流速 / 断面中位数")
    ax[1].set_title("近临界处近底流速并不更高\ncorr = %.2f" % summary["corr_gamma_ub"])
    ax[1].grid(alpha=.3, axis="y")

    # (c) 各断面超临界 / 近临界占比
    cs2 = [c for c in rows]
    sup = [100 * rows[c]["superA"] for c in cs2]
    near = [100 * rows[c]["nearA"] for c in cs2]
    yy = np.arange(len(cs2))
    ax[2].barh(yy, sup, color="#d1495b", label="超临界 γ>1.4")
    ax[2].barh(yy, near, left=sup, color="#f4a261", label="近临界 0.8–1.4")
    ax[2].set_yticks(yy); ax[2].set_yticklabels(cs2, fontsize=8)
    ax[2].invert_yaxis(); ax[2].set_xlabel("占断面长度 (%)")
    ax[2].set_title("临界段只占少数：陡坡断面才有")
    ax[2].legend(fontsize=8); ax[2].grid(alpha=.3, axis="x")

    plt.tight_layout()
    out = os.path.join(PROJ, "results/criticality_diag.png")
    plt.savefig(out, dpi=165)
    print("→", out)
    print(json.dumps({k: summary[k] for k in ("n_profile_cases", "n_points", "corr_gamma_ub")},
                     ensure_ascii=False))
    for c in cs2:
        r = rows[c]
        print("%-7s α常 %.3f | α近底 %.3f | γmax A %.2f B %.2f | 超临A %5.1f%% 超临B %5.1f%%"
              % (c, r["alpha_const"], r["alpha_bottom_med"] or float("nan"),
                 r["gammaA_max"], r["gammaB_max"] or float("nan"),
                 100 * r["superA"], 100 * (r["superB"] or 0)))


if __name__ == "__main__":
    main()
