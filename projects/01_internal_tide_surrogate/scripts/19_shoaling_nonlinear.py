"""19_shoaling_nonlinear.py —— 剔除浅化效应后的临界性检验 + 非线性强度检验

两件事：
 1) 浅化效应量化：Ub ∝ H^β，用 β 归一化后再看 γ 与流速的关系
 2) 非线性强度：M2/M4 谐波最小二乘拟合，M4/M2 与非 M2 能量占比，看临界段是否增强
"""
import os, json
import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OMEGA = 2 * np.pi / (12.42 * 3600.0); N0 = 0.00178
F0 = 2 * 7.2921e-5 * np.sin(np.radians(20.0))
ALPHA = np.sqrt((OMEGA ** 2 - F0 ** 2) / (N0 ** 2 - OMEGA ** 2))
CASES = ["r01", "r02", "r03", "r05", "r06gz", "r07", "r08", "jmnw3", "nw8", "l13", "l8", "l9"]


def load(case):
    d = np.load(os.path.join(PROJ, "data/ml/schism_2dv_%s.npz" % case))
    H = d["H"].astype(float); x = d["x_km"].astype(float) * 1000.0
    return d["u"].astype(float), d["t"].astype(float), H, x, d["z"][0]


def main():
    G, U, HH = [], [], []
    betas, nlin = {}, {}
    for c in CASES:
        u, t, H, x, z = load(c)
        T, NX, NZ = u.shape
        g = np.abs(np.gradient(H, x)) / ALPHA
        Ub = np.sqrt((u[:, :, :3] ** 2).mean(axis=(0, 2)))
        m = Ub > 1e-6
        betas[c] = float(np.polyfit(np.log(H[m]), np.log(Ub[m]), 1)[0])
        G.append(g); U.append(Ub); HH.append(H)

        # 谐波拟合
        w2 = 2 * np.pi / (12.4206 / 24.0)
        X = np.stack([np.cos(w2 * t), np.sin(w2 * t), np.cos(2 * w2 * t), np.sin(2 * w2 * t),
                      np.ones_like(t)], 1)
        Y = u.reshape(T, -1)
        co, *_ = np.linalg.lstsq(X, Y, rcond=None)
        A2 = np.hypot(co[0], co[1]).reshape(NX, NZ)
        A4 = np.hypot(co[2], co[3]).reshape(NX, NZ)
        res = Y - X @ co
        nl = np.sqrt((res ** 2).mean(0)).reshape(NX, NZ) / (np.sqrt((Y ** 2).mean(0)).reshape(NX, NZ) + 1e-12)
        nlin[c] = dict(gamma=g, m4m2=(A4 / (A2 + 1e-9))[:, :5].mean(1), nonm2=nl[:, :5].mean(1))

    g = np.concatenate(G); U = np.concatenate(U); HH = np.concatenate(HH)
    fit = np.polyfit(np.log(HH), np.log(U), 1)
    Uhat = U / np.exp(np.polyval(fit, np.log(HH)))
    r_raw = float(np.corrcoef(g, U)[0, 1]); r_hat = float(np.corrcoef(g, Uhat)[0, 1])
    print("全局 Ub ∝ H^%.2f  各断面 β %.2f~%.2f" % (fit[0], min(betas.values()), max(betas.values())))
    print("corr(γ,Ub) 原始 %.3f → 去浅化 %.3f" % (r_raw, r_hat))

    # 去浅化后分箱
    bins = [(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.0), (1.0, 1.4), (1.4, 3.0), (3.0, 99)]
    rows = []
    for a, b in bins:
        m = (g >= a) & (g < b)
        if m.sum() > 5:
            rows.append(dict(lo=a, hi=b, n=int(m.sum()), u_raw=float(U[m].mean()),
                             u_hat=float(Uhat[m].mean()), H=float(HH[m].mean())))
    print("\n%-12s %5s %9s %9s %8s" % ("γ区间", "n", "Ub(m/s)", "去浅化Ub", "平均H(m)"))
    for r in rows:
        print("%-12s %5d %9.4f %9.4f %8.0f" % ("%.1f–%.1f" % (r["lo"], r["hi"]), r["n"],
                                               r["u_raw"], r["u_hat"], r["H"]))
    json.dump(dict(beta=fit[0], betas=betas, corr_raw=r_raw, corr_hat=r_hat, bins=rows),
              open(os.path.join(PROJ, "results/shoaling_nonlinear.json"), "w"), indent=1)

    # ---------------- 图 ----------------
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.6))

    ax[0].loglog(HH, U, ".", ms=2, alpha=.25, color="#4c78a8")
    hh = np.logspace(np.log10(HH.min()), np.log10(HH.max()), 50)
    ax[0].loglog(hh, np.exp(np.polyval(fit, np.log(hh))), "r-", lw=1.6,
                 label="Ub ∝ H$^{%.2f}$" % fit[0])
    ax[0].set_xlabel("水深 H (m)"); ax[0].set_ylabel("近底流速 rms (m/s)")
    ax[0].set_title("浅化效应：水越浅流速越大\ncorr(log Ub, log H) = %.2f" % np.corrcoef(np.log(U), np.log(HH))[0, 1])
    ax[0].legend(fontsize=9); ax[0].grid(alpha=.3, which="both")

    cen = np.arange(len(rows))
    ur = np.array([r["u_raw"] for r in rows]); uh = np.array([r["u_hat"] for r in rows])
    ax[1].bar(cen - .2, ur / ur.mean(), .4, label="原始 Ub（未剔除浅化）", color="#9ecae1", edgecolor="k", lw=.3)
    ax[1].bar(cen + .2, uh / uh.mean(), .4, label="剔除浅化后 Ub", color="#d1495b", edgecolor="k", lw=.3)
    ax[1].set_xticks(cen); ax[1].set_xticklabels(["%g–%g" % (r["lo"], r["hi"]) if r["hi"] < 10 else "%g+" % r["lo"] for r in rows], fontsize=7.5)
    ax[1].set_xlabel("临界性 γ"); ax[1].set_ylabel("近底流速（相对自身均值）")
    ax[1].set_title("剔除浅化后，γ 与流速无关\ncorr %.2f → %.2f" % (r_raw, r_hat))
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.3, axis="y")

    bb = [(0, .4), (.4, .8), (.8, 1.2), (1.2, 2.0), (2.0, 99)]
    pos = np.arange(len(bb))
    for c, col, mk in [("nw8", "#d1495b", "o"), ("r07", "#f4a261", "s"),
                       ("l9", "#2a9d8f", "^"), ("l8", "#6a4c93", "v")]:
        d = nlin[c]; ys = []
        for a, b in bb:
            m = (d["gamma"] >= a) & (d["gamma"] < b)
            ys.append(d["m4m2"][m].mean() if m.sum() >= 3 else np.nan)
        ax[2].plot(pos, ys, mk + "-", color=col, lw=1.5, ms=6,
                   label="%s (r=%.2f)" % (c, np.corrcoef(d["gamma"], d["m4m2"])[0, 1]))
    ax[2].axvspan(1.5, 2.5, color="0.9", zorder=0)
    ax[2].set_xticks(pos)
    ax[2].set_xticklabels(["0–0.4", "0.4–0.8", "0.8–1.2\n(近临界)", "1.2–2", ">2"], fontsize=8)
    ax[2].set_xlabel("临界性 γ 区间"); ax[2].set_ylabel("近底 M4/M2 振幅比")
    ax[2].set_title("非线性强度在近临界处是否增强")
    ax[2].legend(fontsize=8); ax[2].grid(alpha=.3)

    plt.tight_layout()
    out = os.path.join(PROJ, "results/shoaling_nonlinear.png")
    plt.savefig(out, dpi=165); print("\n→", out)


if __name__ == "__main__":
    main()
