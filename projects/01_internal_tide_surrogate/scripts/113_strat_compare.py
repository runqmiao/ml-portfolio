#!/usr/bin/env python3
"""113_strat_compare.py —— 层结 A/B 对照：同一断面，"现用单一剖面" vs "GLORYS 真实剖面"

比三件事：
  1) |u_bc| 99 分位的时间演化与增长倍数（4 d → 末段）
  2) M2 / M4 振幅与谐波比（断面同一列上做最小二乘拟合）
  3) 近底剪切 |du/dz| 的均方根（每列最低 10% 水柱内的层）

公平性：两条算例帧数可能不同，只比到共同的最大时间。

用法（需 netCDF4 → pyschism 环境）：
  ~/anaconda3/envs/pyschism/bin/python scripts/113_strat_compare.py r08 r07 r01
输出：results/strat_ab.json + results/strat_ab.png
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from importlib import import_module
_argv = sys.argv[:]
sys.argv = [sys.argv[0]]          # 防止 90_export_dataset 的模块级循环读到我们的参数
ex = import_module("90_export_dataset")
sys.argv = _argv

rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
rcParams["axes.unicode_minus"] = False
RES = os.path.join(PROJ, "results")
M2 = 12.42
M4 = 6.21


def harmonic(u_ts, t_h):
    out = {}
    for name, per in [("M2", M2), ("M4", M4)]:
        w = 2 * np.pi / per
        A = np.column_stack([np.cos(w * t_h), np.sin(w * t_h), np.ones_like(t_h)])
        coef, *_ = np.linalg.lstsq(A, u_ts, rcond=None)
        out[name] = float(np.hypot(coef[0], coef[1]))
    return out


def metrics(case, tmax=None):
    u, z, e, t, xs, h = ex.read_case(case)
    if tmax is not None:
        m = t <= tmax
        u, z, t = u[m], z[m], t[m]
    ubc = u - u.mean(axis=2, keepdims=True)
    q = np.array([np.percentile(np.abs(ubc[i]), 99) for i in range(ubc.shape[0])])
    t_h = t * 24.0

    i4 = int(np.argmin(np.abs(t - 4.0)))
    q4, qe = float(q[i4]), float(np.mean(q[-5:]))

    j = int(0.6 * ubc.shape[1])
    k = int(0.7 * ubc.shape[2])
    sel = t >= 4.0
    har = harmonic(ubc[sel, j, k], t_h[sel]) if sel.sum() > 40 else {"M2": np.nan, "M4": np.nan}

    du = np.abs(np.diff(ubc, axis=2))
    dz = np.abs(np.diff(z, axis=2)) + 1e-6
    sh = (du / dz)[:, :, :max(2, int(0.1 * ubc.shape[2]))]
    shear = float(np.sqrt(np.nanmean(sh ** 2)))

    return dict(n=int(ubc.shape[0]), t_end=float(t[-1]), q=q.tolist(), t=t.tolist(),
                q4=q4, q_end=qe, growth=qe / q4 if q4 else np.nan,
                M2=har["M2"], M4=har["M4"],
                ratio=har["M4"] / har["M2"] if har["M2"] else np.nan,
                shear=shear, L=float(xs[-1]), Hmin=float(h.min()))


def main():
    bases = sys.argv[1:] or ["r08", "r07", "r01"]
    res, pairs, common = {}, [], {}
    for b in bases:
        tt = {}
        for tag, name in [("orig", "schism_2dv_" + b), ("real", "schism_2dv_%s_real" % b)]:
            try:
                r0 = metrics(name)
                tt[tag] = r0["t_end"]
                res[(b, tag)] = r0
            except Exception as e_:
                print("跳过 %s/%s：%s" % (b, tag, e_))
        if len(tt) == 2:
            tmax = min(tt.values())
            common[b] = tmax
            for tag, name in [("orig", "schism_2dv_" + b), ("real", "schism_2dv_%s_real" % b)]:
                res[(b, tag)] = metrics(name, tmax=tmax)   # 截到共同时间窗，公平比较
            pairs.append(b)

    print("\n共同时间窗：%s" % ", ".join("%s=%.2f d" % (b, common[b]) for b in pairs))
    print("%-6s %-4s %6s %7s %9s %9s %8s %8s" % (
        "断面", "层结", "帧数", "t末/d", "|u|99@4d", "|u|99末", "增长", "M4/M2"))
    for b in pairs:
        for tag in ("orig", "real"):
            r = res[(b, tag)]
            print("%-6s %-4s %6d %7.2f %9.4f %9.4f %7.2fx %8.3f" % (
                b, "现用" if tag == "orig" else "真实", r["n"], r["t_end"],
                r["q4"], r["q_end"], r["growth"], r["ratio"]))

    print("\n%-6s %16s %18s %22s" % ("断面", "增长倍数", "M4/M2", "近底剪切"))
    for b in pairs:
        o, r = res[(b, "orig")], res[(b, "real")]
        print("%-6s %7.2f→%6.2f %9.3f→%8.3f %10.2e→%10.2e" % (
            b, o["growth"], r["growth"], o["ratio"], r["ratio"], o["shear"], r["shear"]))

    json.dump({"%s_%s" % k: v for k, v in res.items()},
              open(os.path.join(RES, "strat_ab.json"), "w"), ensure_ascii=False, indent=1)

    if pairs:
        fig, axes = plt.subplots(1, len(pairs), figsize=(4.6 * len(pairs), 4.2), squeeze=False)
        for ax, b in zip(axes[0], pairs):
            for tag, lab, cs in [("orig", "现用单一剖面", "#d16a4a"),
                                 ("real", "GLORYS 真实剖面", "#2b7bba")]:
                r = res[(b, tag)]
                den = np.mean(r["q"][:3]) if r["t_end"] < 4.0 else r["q4"]
                ax.plot(r["t"], np.array(r["q"]) / den, lw=1.8, color=cs, label=lab)
            ax.axhline(1.0, ls=":", c="k", lw=1)
            ax.set_xlabel("时间 / d")
            ax.set_ylabel(r"$|u_{bc}|_{99}$（按 4 d 归一）")
            ax.set_title("%s（%s）" % (b, "浅陆架" if b != "r01" else "全深海对照"), fontsize=11)
            ax.grid(alpha=.3)
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(RES, "strat_ab.png"), dpi=170)
        print("\nsaved results/strat_ab.png")


if __name__ == "__main__":
    main()
