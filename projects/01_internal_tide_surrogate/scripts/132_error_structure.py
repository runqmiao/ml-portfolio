# -*- coding: utf-8 -*-
"""132_error_structure.py —— 误差结构诊断：是"水平相位错位"还是"垂向结构错"？

背景：两个互不相干的改动都在 r01 断面上出彩——
  §17 列式共享权重（沿 x 完全共享、只能逐列改垂向剖面）：r01 10.58 vs UNet 12.64
  §18 均值一致性损失：r01 18.31→14.85（seed0，seed1 又反转）
若两件事同源，最可能的解释是：r01 的误差以**垂向结构、水平大尺度**为主，
不需要水平锐化，于是"逐列能改"与"时均能对齐"都碰到收益。

量四件事（体积加权、t≥4 d、81 帧）：
  ① 三分量正交分解：E = 列平均(只随 x) + 行平均(只随 z) + 二维残差
     加权内积 <A,B>_w = Σ w·A·B，三项能量严格相加 = 100%
  ② 水平尺度：误差能量的水平波数质心、>10 km 尺度能量占比、中位波长 λ50
  ③ 谱各向异性：kx/kz 质心比（归到同一量纲）
  ④ M2 复解调：误差里多少来自振幅、多少来自相位

对象：UNet 7 留一基线（results/model_loo_t_<i>.pt）。断面 nw8(3)/jmnw3(5)/r01(7)/r08(8)。
用法：MPLCONFIGDIR=/tmp/mplfix ~/anaconda3/envs/celt_env/bin/python scripts/132_error_structure.py
"""
import os, sys, json, argparse, importlib.util
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in ["PingFang HK", "Hiragino Sans GB", "Arial Unicode MS"]:
    try:
        font_manager.findfont(f, fallback_to_default=False); plt.rcParams["font.family"] = f; break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROJ, "src"))
spec = importlib.util.spec_from_file_location("bm", os.path.join(HERE, "120_band_metrics.py"))
B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
B.TCTX, B.TCTX_ZERO = 0, False
R = os.path.join(PROJ, "results")


def three_parts(E, w):
    """加权正交三分量，三个能量占比严格相加为 1。"""
    wz = w.sum(axis=0) + 1e-30
    wx = w.sum(axis=1) + 1e-30
    m1 = (w * E).sum(axis=1) / wx
    e1 = m1[:, None]
    Rm = E - e1
    m2 = (w * Rm).sum(axis=0) / wz
    e2 = m2[None, :]
    e3 = Rm - e2
    en = lambda f: float((w * f ** 2).sum())
    tot = en(E) + 1e-30
    return dict(col_only=en(e1) / tot, row_only=en(e2) / tot, resid2d=en(e3) / tot)


def horiz_scale(E, dx_km, w):
    """水平波数累积：kx 质心、>10 km 尺度能量占比、中位波长 λ50。"""
    nx, nz = E.shape
    W = np.hanning(nx)[:, None] * np.ones((1, nz))
    F = np.abs(np.fft.rfft((E - E.mean(0)) * W, axis=0)) ** 2
    kx = np.fft.rfftfreq(nx, d=dx_km)
    P = (F * w.sum(axis=0)[None, :]).sum(axis=1)
    P = P / (P.sum() + 1e-30)
    cen = float((kx * P).sum())
    big = float(P[(kx > 0) & (kx < 1 / 10.0)].sum())
    pos = kx > 0
    cum = np.cumsum(P[pos]); cum /= cum[-1] + 1e-30
    lam = 1.0 / np.maximum(kx[pos], 1e-12)
    lam50 = float(lam[min(np.searchsorted(cum, .5), len(lam) - 1)])
    return dict(kx_centroid=cen, frac_gt10km=big, lam_at50=lam50)


def fine_frac(E, dx_km, w):
    """最细一个倍频程（λ < 4dx）的能量占比：衡量"必须凭空造出的水平细结构"。"""
    nx, nz = E.shape
    W = np.hanning(nx)[:, None] * np.ones((1, nz))
    F = np.abs(np.fft.rfft((E - E.mean(0)) * W, axis=0)) ** 2
    kx = np.fft.rfftfreq(nx, d=dx_km)
    P = (F * w.sum(axis=0)[None, :]).sum(axis=1)
    P = P / (P.sum() + 1e-30)
    return float(P[kx > 1.0 / (4 * dx_km)].sum())


def aniso_kz(E, dx_km, dz_m):
    """2D 谱 kz/kx 质心比（同量纲）。"""
    nx, nz = E.shape
    W = np.outer(np.hanning(nx), np.hanning(nz))
    F = np.fft.fftshift(np.abs(np.fft.fft2((E - E.mean()) * W)) ** 2)
    kx = np.fft.fftshift(np.fft.fftfreq(nx, d=dx_km))
    kz = np.fft.fftshift(np.fft.fftfreq(nz, d=dz_m / 100.0))
    m = F > F.max() * 1e-4
    cx = float((np.abs(kx)[:, None] * F * m).sum() / (F * m).sum())
    cz = float((np.abs(kz)[None, :] * F * m).sum() / (F * m).sum())
    return dict(kx=cx, kz=cz, aniso=10.0 * cz / (cx + 1e-30))


def amp_phase_split(ap, at, dt_h, f0, w):
    nt = ap.shape[0]
    tt = np.arange(nt) * dt_h
    e = np.exp(-2j * np.pi * f0 * tt)[:, None, None]
    Ap = (ap * e).mean(0) * 2; At = (at * e).mean(0) * 2
    dA = np.abs(np.abs(Ap) - np.abs(At))
    dP = np.abs(At) * np.abs(1 - np.exp(1j * (np.angle(Ap) - np.angle(At))))
    ep = float((w * dA ** 2).sum()); eph = float((w * dP ** 2).sum())
    return dict(amp_share=ep / (ep + eph + 1e-30), phase_share=eph / (ep + eph + 1e-30),
                dphi_med_deg=float(np.median(np.abs(np.angle(Ap) - np.angle(At))) * 180 / np.pi))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--idx", default="3,5,7,8", help="断面编号，逗号分隔")
    ap.add_argument("--tag", default="", help="输出后缀；非默认断面集合时不画图")
    a = ap.parse_args()
    idxs = [int(v) for v in a.idx.split(",")]
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    out = {}
    for ci in idxs:
        case, period_h = B.CASES[ci]
        sd0 = torch.load(os.path.join(PROJ, "results", "model_loo_t_%d.pt" % ci), map_location="cpu")
        nin0 = sd0["e1.0.weight"].shape[1]
        B.MEANCTX = nin0 > 7
        net = B.UNet2d(nin0, 1, base=24).to(dev); net.load_state_dict(sd0); net.eval()
        pred, base, truth, tt, zz, H, elev, x_km, dz = B.infer_case(case, period_h, net, dev)
        dt_h = float(np.median(np.diff(tt)) * 24.0)
        w = dz / (dz.sum(axis=2, keepdims=True) + 1e-30)
        wm = w[0] if w.ndim == 3 else w
        wm = wm / wm.mean()
        dx_km = float(np.median(np.diff(x_km))); dz_m = float(np.median(dz))
        f0 = 1.0 / period_h

        tm = truth.mean(0); pm = pred.mean(0)
        Em = pm - tm
        ap = pred - pm; at = truth - tm
        Ea = ap - at

        p_m = three_parts(Em, wm)
        hs = horiz_scale(Em, dx_km, wm)
        an = aniso_kz(Em, dx_km, dz_m)

        pw, pws = np.zeros(3), 0.0
        for k in range(Ea.shape[0]):
            ek = float((wm * Ea[k] ** 2).sum())
            pp = three_parts(Ea[k], wm)
            pw += ek * np.array([pp["col_only"], pp["row_only"], pp["resid2d"]]); pws += ek
        pw /= (pws + 1e-30)
        step = 8
        hh = [horiz_scale(Ea[k], dx_km, wm) for k in range(0, Ea.shape[0], step)]
        hs2 = {k: float(np.mean([h[k] for h in hh])) for k in hh[0]}
        an2 = {k: float(np.mean([aniso_kz(Ea[j], dx_km, dz_m)[k] for j in range(0, Ea.shape[0], step)]))
               for k in ("kx", "kz", "aniso")}
        # 信号（扰动真值）的水平尺度与最细倍频程，用于网格归一化对比
        hs_t = [horiz_scale(at[k], dx_km, wm) for k in range(0, Ea.shape[0], step)]
        ff_t = [fine_frac(at[k], dx_km, wm) for k in range(0, Ea.shape[0], step)]
        ff_e = [fine_frac(Ea[k], dx_km, wm) for k in range(0, Ea.shape[0], step)]
        m2 = amp_phase_split(ap, at, dt_h, f0, wm)
        rlw = lambda p, t: float(np.sqrt((w * (p - t) ** 2).sum() / ((w * t ** 2).sum() + 1e-30)))
        out[case] = dict(w_total=rlw(pred, truth), w_mean=rlw(pm, tm), w_anom=rlw(ap, at),
                         dx_km=dx_km, dz_m=dz_m,
                         parts_mean=p_m, parts_anom=dict(zip(["col_only", "row_only", "resid2d"], pw.tolist())),
                         hs_mean=hs, hs_anom=hs2, aniso_mean=an, aniso_anom=an2, m2=m2,
                         lam50_truth=float(np.mean([h["lam_at50"] for h in hs_t])),
                         fine_frac_err=float(np.mean(ff_e)), fine_frac_truth=float(np.mean(ff_t)))
        print("== %-22s 总%.2f 时均%.2f 扰动%.2f  (dx=%.2f km, dz=%.0f m)"
              % (case, 100 * out[case]["w_total"], 100 * out[case]["w_mean"], 100 * out[case]["w_anom"], dx_km, dz_m))
        print("   时均三分量 列%.0f 行%.0f 二维%.0f | 扰动 列%.0f 行%.0f 二维%.0f"
              % (100 * p_m["col_only"], 100 * p_m["row_only"], 100 * p_m["resid2d"],
                 100 * pw[0], 100 * pw[1], 100 * pw[2]))
        print("   水平尺度 时均 kx=%.3f/km >10km占%.0f%% λ50=%.1f km | 扰动 kx=%.3f >10km占%.0f%%"
              % (hs["kx_centroid"], 100 * hs["frac_gt10km"], hs["lam_at50"],
                 hs2["kx_centroid"], 100 * hs2["frac_gt10km"]))
        print("   信号λ50=%.1f km  误差λ50=%.1f km  比值=%.2f | 最细倍频程能量 误差%.0f%% 信号%.0f%%"
              % (out[case]["lam50_truth"], hs2["lam_at50"],
                 hs2["lam_at50"] / (out[case]["lam50_truth"] + 1e-30),
                 100 * out[case]["fine_frac_err"], 100 * out[case]["fine_frac_truth"]))
        print("   各向异性 时均 %.1f (kz=%.3f/100m) | 扰动 %.1f | M2 幅%.0f%% 相%.0f%% 中位相差%.0f°"
              % (an["aniso"], an["kz"], an2["aniso"], 100 * m2["amp_share"], 100 * m2["phase_share"],
                 m2["dphi_med_deg"]))
        if dev == "mps":
            torch.mps.empty_cache()

    fn = "error_structure%s.json" % a.tag
    json.dump(out, open(os.path.join(R, fn), "w"), indent=1, ensure_ascii=False)
    if a.tag:
        print("saved results/" + fn); return

    cs = list(out); lab = [c.replace("schism_2dv_", "") for c in cs]; x = np.arange(len(cs))
    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(2, 2, hspace=.36, wspace=.24)

    ax = fig.add_subplot(gs[0, 0])
    bot = np.zeros(len(cs))
    for k, nm, col in [("col_only", "列平均（只随 x）", "#9ecae1"),
                       ("row_only", "行平均（只随 z）", "#08519c"),
                       ("resid2d", "二维残差", "#fdae6b")]:
        v = np.array([100 * out[c]["parts_mean"][k] for c in cs])
        ax.bar(x, v, .55, bottom=bot, label=nm, color=col, edgecolor="w", lw=.5); bot += v
    ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylabel("占时均误差能量（%）")
    ax.set_title("(a) 时均误差三分量（加权正交，合计 100%）", fontsize=11)
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.06), ncol=3)
    ax.set_ylim(0, 104)

    ax = fig.add_subplot(gs[0, 1])
    # r01：UNet vs col192 × 两个 seed，拆时均/扰动（读 120 的 json）
    J = lambda f: json.load(open(os.path.join(R, "band_metrics%s.json" % f)))["schism_2dv_r01"]
    arms = [("UNet\nseed0", "_sta_ctl", "#6baed6"), ("col192\nseed0", "_col192", "#08519c"),
            ("UNet\nseed1", "_unet_r01_s1", "#fdae6b"), ("col192\nseed1", "_col192_r01_s1", "#a63603")]
    xs = np.arange(len(arms))
    ax.bar(xs - .19, [100 * J(a[1])["w_relL2_mean"] for a in arms], .36, label="时均", color="#08519c")
    ax.bar(xs + .19, [100 * J(a[1])["w_relL2_anom"] for a in arms], .36, label="扰动", color="#fdae6b")
    for i, a in enumerate(arms):
        ax.text(i, 26.5, "总%.1f" % (100 * J(a[1])["w_relL2"]), ha="center", fontsize=8.5, weight="bold")
    ax.set_xticks(xs); ax.set_xticklabels([a[0] for a in arms], fontsize=8.5)
    ax.set_ylabel("体积加权相对 L2（%）"); ax.set_ylim(0, 29)
    ax.set_title("(b) r01：col192 的优势跨种子一致，主要落在时均", fontsize=11)
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.10), ncol=2)
    ax.grid(axis="y", alpha=.25)

    ax = fig.add_subplot(gs[1, 0])
    wd = .38
    ax.bar(x - wd / 2, [100 * out[c]["fine_frac_err"] for c in cs], wd, label="误差", color="#08519c")
    ax.bar(x + wd / 2, [100 * out[c]["fine_frac_truth"] for c in cs], wd, label="信号", color="#9ecae1")
    ax.set_xticks(x); ax.set_xticklabels(lab)
    ax.set_ylabel("最细倍频程（λ < 4dx）能量占比（%）")
    ax.set_ylim(0, 108)
    ax.set_title("(c) 网格归一化：误差有没有落在'网格最细一档'", fontsize=11)
    for i, c in enumerate(cs):
        ax.text(i, 100, "λe/λs=%.1f" % (out[c]["hs_anom"]["lam_at50"] / (out[c]["lam50_truth"] + 1e-30)),
                ha="center", fontsize=7.5)
    ax.legend(fontsize=8, frameon=False); ax.grid(axis="y", alpha=.25)

    ax = fig.add_subplot(gs[1, 1])
    wd = .38
    ax.bar(x - wd / 2, [100 * out[c]["m2"]["amp_share"] for c in cs], wd, label="振幅错", color="#238b45")
    ax.bar(x + wd / 2, [100 * out[c]["m2"]["phase_share"] for c in cs], wd, label="相位错", color="#d94801")
    for i, c in enumerate(cs):
        ax.text(i, 101, "Δφ=%.0f°" % out[c]["m2"]["dphi_med_deg"], ha="center", fontsize=7.5)
    ax.set_ylim(0, 112); ax.set_xticks(x); ax.set_xticklabels(lab)
    ax.set_ylabel("占 M2 误差能量（%）")
    ax.set_title("(d) M2 幅/相：相位错各断面相当，不是区分项", fontsize=11)
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.06), ncol=2)
    ax.grid(axis="y", alpha=.25)

    fig.suptitle("误差结构诊断：r01 与其余断面的差别在哪", fontsize=13, y=.975)
    fig.savefig(os.path.join(R, "error_structure.png"), dpi=160, bbox_inches="tight")
    fig.savefig(os.path.join(R, "error_structure.pdf"), bbox_inches="tight")
    print("saved results/error_structure.png")


if __name__ == "__main__":
    main()
