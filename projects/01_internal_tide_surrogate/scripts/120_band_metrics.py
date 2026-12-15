# -*- coding: utf-8 -*-
"""120_band_metrics.py —— 分频段 / 分模态评估（借鉴 NeuralSWM, Sci. Adv. 2026, eaei3813）。

为什么要有这个脚本：
  原来的评估只有 4 个标量（relL2 / RMSE / 近底 RMSE），整场误差被低频大能量主导，
  看不出"网络到底改善了哪个尺度的结构"。NeuralSWM 用"分频段一维相关 + 频向二维相关"
  证明模型不是只拟合了大尺度能量；这里把同一思路搬到 2DV 内潮场：
    ① 时间频段：M2 带 / M4 带 / 高频带，各算相关与能量比
    ② 空间二维：每个 (x,z) 点上沿时间的相关，出一张图看哪里差
    ③ 垂向模态：对真值做 EOF，投影预测，比较模态能量分配与模态系数相关

关键设计：
  - 用留一模型（model_loo_t_<idx>.pt）在各断面上做全窗口推理（t>=4 d，81 帧），
    测试段是 96 h / 7.7 个 M2 周期，而不是原来 35% 段的 29 帧。
  - 逐帧独立推理，不做任何时间平滑，band 相关才有意义。

用法：
  ~/anaconda3/envs/celt_env/bin/python scripts/120_band_metrics.py
  ~/anaconda3/envs/celt_env/bin/python scripts/120_band_metrics.py --idx 3,4,5
"""
import os, sys, json, argparse
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import rcParams
from matplotlib.colors import LogNorm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROJ, "src"))
from celt_resnn.models.fno import UNet2d, ColumnNet1d  # noqa: E402

NX, NZ, NXC, NZC = 251, 61, 63, 21
T_MIN = 4.0
MEANCTX = False
R = os.path.join(PROJ, "results")

# 与 108_run_generalization.sh 完全一致的算例表（顺序不能改，留一模型按编号取）
CASES = [("schism_2dv_r06gz", 12.4206), ("schism_2dv_r06gz_k1amp", 23.9345),
         ("schism_2dv_r06gz_damp", 12.4206), ("schism_2dv_nw8", 12.4206),
         ("schism_2dv_r05", 12.4206), ("schism_2dv_jmnw3", 12.4206),
         ("schism_2dv_r02", 12.4206), ("schism_2dv_r01", 12.4206),
         ("schism_2dv_r08", 12.4206), ("schism_2dv_l13", 12.4206)]
SIG = ((np.arange(NZ) + 0.5) / NZ).astype("f4")


# ---------------------------------------------------------------- 数据与推理
def load_case(case):
    d = np.load(os.path.join(PROJ, "data", "ml", case + ".npz"))
    u, z, H, t = d["u"].astype("f4"), d["z"].astype("f4"), d["H"].astype("f4"), d["t"]
    dz = np.diff(np.concatenate([(-H)[None, :, None] * np.ones((u.shape[0], 1, 1)), z], axis=2), axis=2)
    ubc = u - ((u * dz).sum(2) / dz.sum(2))[:, :, None]     # 去深度平均 → 斜压分量
    return ubc.astype("f4"), z, H, t, d["elev"].astype("f4"), d["x_km"]


def make_input(u_one, H, ph, is_k1, past=(), mean=None):
    """复刻 97_multi_case.py 的 make()：sample 归一化 + 7 通道输入。"""
    c0 = F.interpolate(torch.from_numpy(u_one)[None, None], size=(NXC, NZC),
                       mode="bilinear", align_corners=False, antialias=True)
    up0 = F.interpolate(c0, size=(NX, NZ), mode="bilinear", align_corners=False)[0, 0]
    smp = float(torch.sqrt((up0 ** 2).mean())) + 1e-8
    f = u_one / smp
    c = F.interpolate(torch.from_numpy(f)[None, None], size=(NXC, NZC),
                      mode="bilinear", align_corners=False, antialias=True)
    up = F.interpolate(c, size=(NX, NZ), mode="bilinear", align_corners=False)[0, 0]
    ch = [up,
          torch.from_numpy(SIG)[None, :].expand(NX, NZ),
          torch.from_numpy(H / 3823.0)[:, None].expand(NX, NZ),
          torch.full((NX, NZ), float(np.cos(ph))),
          torch.full((NX, NZ), float(np.sin(ph))),
          torch.full((NX, NZ), 0.0 if is_k1 else 1.0),
          torch.full((NX, NZ), 1.0 if is_k1 else 0.0)]
    if mean is not None:
        cm = F.interpolate(torch.from_numpy(mean / smp)[None, None], size=(NXC, NZC),
                           mode="bilinear", align_corners=False, antialias=True)
        ch.append(F.interpolate(cm, size=(NX, NZ), mode="bilinear", align_corners=False)[0, 0])
    for p in past:
        cp = F.interpolate(torch.from_numpy(p / smp)[None, None], size=(NXC, NZC),
                           mode="bilinear", align_corners=False, antialias=True)
        ch.append(F.interpolate(cp, size=(NX, NZ), mode="bilinear", align_corners=False)[0, 0])
    return torch.stack(ch), smp, up


def infer_case(case, period_h, model, dev, batch=8):
    ubc, z, H, t, elev, x_km = load_case(case)
    sel = np.where(t >= T_MIN)[0]
    is_k1 = period_h > 18.0
    mbar = ubc[sel].mean(0) if MEANCTX else None
    P, B, T = [], [], []
    with torch.no_grad():
        for k in range(0, len(sel), batch):
            ids = sel[k:k + batch]
            xs, ups, ss = [], [], []
            for i in ids:
                past = [] if TCTX_ZERO else [ubc[i - k] for k in range(1, TCTX + 1) if i - k >= 0]
                while len(past) < TCTX:
                    past.append(np.zeros_like(ubc[i]))
                x, s, up = make_input(ubc[i], H, 2 * np.pi * (t[i] * 24.0 / period_h), is_k1, past, mbar)
                xs.append(x); ups.append(up[None]); ss.append(s)
            X = torch.stack(xs).to(dev)
            coarse = torch.stack(ups).to(dev)          # 归一化后的双线性粗场
            pred = coarse + model(X)
            sc = torch.tensor(ss, dtype=torch.float32).to(dev).view(-1, 1, 1, 1)
            P.append((pred * sc).cpu().numpy()[:, 0])
            B.append((coarse * sc).cpu().numpy()[:, 0])
            T.append(np.stack([ubc[i] for i in ids]))
    Zs = z[sel]
    dz = np.maximum(np.diff(np.concatenate([(-H)[None, None, :].transpose(0, 2, 1) * np.ones((len(sel), 1, 1)), Zs], axis=2), axis=2), 0)
    return np.concatenate(P), np.concatenate(B), np.concatenate(T), t[sel], Zs, H, elev[sel], x_km, dz


# ---------------------------------------------------------------- 指标
def cc(a, b):
    a = np.asarray(a, float).ravel(); b = np.asarray(b, float).ravel()
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-30))


def band_mask(freqs, lo, hi, taper=0.2):
    w = np.zeros_like(freqs)
    bw = hi - lo
    i0, i1 = lo + 0.5 * taper * bw, hi - 0.5 * taper * bw
    w[(freqs >= i0) & (freqs <= i1)] = 1.0
    m = (freqs >= lo) & (freqs < i0)
    if m.any():
        w[m] = 0.5 - 0.5 * np.cos(np.pi * (freqs[m] - lo) / max(i0 - lo, 1e-12))
    m = (freqs > i1) & (freqs <= hi)
    if m.any():
        w[m] = 0.5 + 0.5 * np.cos(np.pi * (freqs[m] - i1) / max(hi - i1, 1e-12))
    return w


def bandpass(x, dt_h, lo, hi):
    nt = x.shape[0]
    fr = np.fft.rfftfreq(nt, d=dt_h)
    w = band_mask(fr, lo, hi)
    return np.fft.irfft(np.fft.rfft(x, axis=0) * w[:, None, None], n=nt, axis=0)


def metrics_for(pred, base, truth, dt_h, fM2, dz):
    """误差按物理成分拆开：时均（稳态剪切） / 潮扰动 / 扰动内各频段 / 垂向模态。

    两套范数并列：未加权（老口径，逐格点等权）与体积加权（按层厚 dz，物理口径）。
    σ 层在近表极薄，未加权会把 0.2% 的水柱放大成 38% 的权重。
    """
    rl = lambda p, t: float(np.linalg.norm(p - t) / (np.linalg.norm(t) + 1e-30))
    w = dz / (dz.sum(axis=2, keepdims=True) + 1e-30)          # (nt,nx,nz) 按列归一
    rlw = lambda p, t: float(np.sqrt((w * (p - t) ** 2).sum() / ((w * t ** 2).sum() + 1e-30)))
    tm, pm, bm = truth.mean(0), pred.mean(0), base.mean(0)
    an, ap, ab = truth - tm, pred - pm, base - bm
    out = {"relL2": rl(pred, truth), "relL2_base": rl(base, truth),
           "w_relL2": rlw(pred, truth), "w_relL2_base": rlw(base, truth),
           "cc": cc(pred, truth), "cc_base": cc(base, truth),
           "relL2_mean": rl(pm, tm), "relL2_mean_base": rl(bm, tm),
           "relL2_anom": rl(ap, an), "relL2_anom_base": rl(ab, an),
           "energy_share_mean": float((tm ** 2).mean() / ((truth ** 2).mean() + 1e-30)),
           "w_relL2_mean": rlw(pm, tm), "w_relL2_mean_base": rlw(bm, tm),
           "w_relL2_anom": rlw(ap, an), "w_relL2_anom_base": rlw(ab, an),
           "w_energy_share_mean": float((w * tm ** 2).sum() / ((w * truth ** 2).sum() + 1e-30)),
           "bands": {}}
    bands = {"LOW": (0.25 * fM2, 0.7 * fM2),
             "M2": (0.7 * fM2, 1.3 * fM2),
             "M4": (1.7 * fM2, 2.3 * fM2),
             "HIGH": (2.5 * fM2, 0.98 / (2 * dt_h))}
    tot_an = (an ** 2).sum() + 1e-30
    for name, (lo, hi) in bands.items():
        pb, tb, bb = bandpass(ap, dt_h, lo, hi), bandpass(an, dt_h, lo, hi), bandpass(ab, dt_h, lo, hi)
        out["bands"][name] = {
            "cc": cc(pb, tb), "cc_base": cc(bb, tb),
            "relL2": rl(pb, tb), "relL2_base": rl(bb, tb),
            "energy_ratio": float((pb ** 2).sum() / ((tb ** 2).sum() + 1e-30)),
            "energy_ratio_base": float((bb ** 2).sum() / ((tb ** 2).sum() + 1e-30)),
            "energy_share_anom": float((tb ** 2).sum() / tot_an),
        }
    # (x,z) 上沿时间的相关
    a0 = truth - truth.mean(0, keepdims=True)
    p0 = pred - pred.mean(0, keepdims=True)
    ccmap = (a0 * p0).sum(0) / (np.sqrt((a0 ** 2).sum(0) * (p0 ** 2).sum(0)) + 1e-30)
    out["ccmap_frac_gt09"] = float((ccmap > 0.9).mean())
    # 局部均方根误差，按全场 RMS 归一化（比逐点相关稳定：不除以近零点）
    errmap = np.sqrt(((pred - truth) ** 2).mean(0)) / (np.sqrt((truth ** 2).mean()) + 1e-30)
    out["errmap_p95"] = float(np.percentile(errmap, 95))
    # 垂向 EOF：在扰动场上做（否则捕捉到的是时均剪切，不是内潮模态）
    nt, nx, nz = an.shape
    sw = np.sqrt(dz.mean((0, 1)) / dz.mean() + 1e-30)        # 层厚平方根权重
    X = an.reshape(-1, nz) * sw; X = X - X.mean(0, keepdims=True)
    _, S, Vt = np.linalg.svd(X, full_matrices=False)
    share_truth = (S ** 2) / (S ** 2).sum()
    def coefs(f):
        Y = f.reshape(-1, nz) * sw; Y = Y - Y.mean(0, keepdims=True)
        return Y @ Vt.T
    cp, cb, ct = coefs(ap), coefs(ab), coefs(an)
    def share(c):
        v = c.var(0); return v / (v.sum() + 1e-30)
    sp, sb = share(cp), share(cb)
    out["modal"] = {
        "share_truth": share_truth.tolist(), "share_pred": sp.tolist(), "share_base": sb.tolist(),
        "share_l1": float(np.abs(sp - share_truth).sum()),
        "share_l1_base": float(np.abs(sb - share_truth).sum()),
        "cc_each": [cc(ct[:, m], cp[:, m]) for m in range(min(8, Vt.shape[0]))],
    }
    # 功率谱（扰动场）
    out["psd"] = [np.abs(np.fft.rfft(f, axis=0)) ** 2 for f in (ap, ab, an)]
    out["freq"] = np.fft.rfftfreq(nt, d=dt_h)
    return out, ccmap, errmap


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--idx", default="3,4,5,6,7,8,9")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--model_dir", default="results", help="留一权重的目录（相对仓库根）")
    ap.add_argument("--suffix", default="", help="输出文件名后缀，如 _wloss")
    ap.add_argument("--tctx", type=int, default=0, help="输入里包含的过去帧数（须与训练一致）")
    ap.add_argument("--tctx_zero", action="store_true", help="对照：时间上下文通道填零")
    a = ap.parse_args()
    dev = ("mps" if torch.backends.mps.is_available() else "cpu") if a.device == "auto" else a.device
    idxs = [int(x) for x in a.idx.split(",")]
    global TCTX, TCTX_ZERO
    TCTX = a.tctx; TCTX_ZERO = a.tctx_zero

    res, maps, errmaps, meta = {}, {}, {}, {}
    for ci in idxs:
        case, period_h = CASES[ci]
        mp = os.path.join(PROJ, a.model_dir, "model_loo_t_%d.pt" % ci)
        if not os.path.exists(mp):
            print("跳过 %s：缺 %s" % (case, os.path.basename(mp))); continue
        sd0 = torch.load(mp, map_location="cpu")
        global MEANCTX
        ks = list(sd0)
        ARCH = "col" if any(k.startswith("c1.") for k in ks) else ("fno" if "spec.w" in " ".join(ks[:6]) else "unet")
        nin0 = sd0["c1.weight"].shape[1] if ARCH == "col" else sd0["e1.0.weight"].shape[1]
        MEANCTX = nin0 > (7 + TCTX)
        cw = int(sd0["c1.weight"].shape[0]) if ARCH == "col" else 64
        net = (ColumnNet1d(nin0, 1, width=cw) if ARCH == "col" else UNet2d(nin0, 1, base=24)).to(dev)
        if "static" in sd0:
            net.static = torch.nn.Parameter(torch.zeros(1, 1, NX, NZ, device=dev))
            net.forward = (lambda f: (lambda x: f(x) + net.static))(net.forward)
        net.load_state_dict(sd0); net.eval()
        pred, base, truth, tt, zz, H, elev, x_km, dz = infer_case(case, period_h, net, dev)
        dt_h = float(np.median(np.diff(tt)) * 24.0)
        m, ccmap, errmap = metrics_for(pred, base, truth, dt_h, 1.0 / period_h, dz)
        m["n_frames"] = int(len(tt)); m["dt_h"] = dt_h
        res[case] = m
        maps[case] = ccmap.astype("f4")
        errmaps[case] = errmap.astype("f4")
        meta[case] = {"x_km": x_km.astype("f4"), "H": H.astype("f4")}
        print("%-24s 帧=%2d 总 %.1f%%(基 %.1f%%) [体积加权 %.1f%%/%.1f%%] 时均 %.1f 扰动 %.1f | "
              "LOW %.1f M2 %.1f M4 %.1f HIGH %.1f | 时均占能 %.0f%%(加权 %.0f%%)"
              % (case, len(tt), 100 * m["relL2"], 100 * m["relL2_base"],
                 100 * m["w_relL2"], 100 * m["w_relL2_base"],
                 100 * m["relL2_mean"], 100 * m["relL2_anom"],
                 100 * m["bands"]["LOW"]["relL2"], 100 * m["bands"]["M2"]["relL2"],
                 100 * m["bands"]["M4"]["relL2"], 100 * m["bands"]["HIGH"]["relL2"],
                 100 * m["energy_share_mean"], 100 * m["w_energy_share_mean"]))
        if dev == "mps":
            torch.mps.empty_cache()

    if not res:
        print("无结果"); return
    keys = list(res)
    agg = {"n_case": len(keys)}
    for name in ["LOW", "M2", "M4", "HIGH"]:
        for f in ["cc", "cc_base", "relL2", "relL2_base", "energy_ratio", "energy_ratio_base"]:
            agg["%s_%s" % (name, f)] = float(np.mean([res[k]["bands"][name][f] for k in keys]))
    for f in ["relL2", "relL2_base", "cc", "cc_base", "ccmap_frac_gt09",
              "relL2_mean", "relL2_mean_base", "relL2_anom", "relL2_anom_base", "energy_share_mean",
              "w_relL2", "w_relL2_base", "w_relL2_mean", "w_relL2_mean_base",
              "w_relL2_anom", "w_relL2_anom_base", "w_energy_share_mean"]:
        agg[f] = float(np.mean([res[k][f] for k in keys]))
    agg["modal_share_l1"] = float(np.mean([res[k]["modal"]["share_l1"] for k in keys]))
    agg["modal_share_l1_base"] = float(np.mean([res[k]["modal"]["share_l1_base"] for k in keys]))
    agg["modal_cc"] = [float(np.mean([res[k]["modal"]["cc_each"][m] for k in keys])) for m in range(6)]
    res["_mean"] = agg
    clean = {k: {kk: vv for kk, vv in v.items() if kk not in ("psd", "freq")}
             for k, v in res.items() if k != "_mean"}
    clean["_mean"] = agg
    json.dump(clean, open(os.path.join(R, "band_metrics%s.json" % a.suffix), "w"), indent=1, ensure_ascii=False)
    np.savez(os.path.join(R, "band_metrics_maps%s.npz" % a.suffix),
             **{("cc_" + k): v for k, v in maps.items()},
             **{("err_" + k): v for k, v in errmaps.items()},
             **{("x_" + k): meta[k]["x_km"] for k in keys},
             **{("H_" + k): meta[k]["H"] for k in keys})
    print("\n[均值 %d 断面] 总 %.1f%%(基 %.1f%%)  时均 %.1f%%(基 %.1f%%)  扰动 %.1f%%(基 %.1f%%)"
          % (agg["n_case"], 100 * agg["relL2"], 100 * agg["relL2_base"],
             100 * agg["relL2_mean"], 100 * agg["relL2_mean_base"],
             100 * agg["relL2_anom"], 100 * agg["relL2_anom_base"]))
    print("            带内相对误差  LOW %.1f M2 %.1f M4 %.1f HIGH %.1f（基线 %.1f %.1f %.1f %.1f）"
          % (100 * agg["LOW_relL2"], 100 * agg["M2_relL2"], 100 * agg["M4_relL2"], 100 * agg["HIGH_relL2"],
             100 * agg["LOW_relL2_base"], 100 * agg["M2_relL2_base"], 100 * agg["M4_relL2_base"],
             100 * agg["HIGH_relL2_base"]))
    print("            时均场占能 %.0f%%（体积加权 %.0f%%）；模态分配 L1 %.3f（基 %.3f）"
          % (100 * agg["energy_share_mean"], 100 * agg["w_energy_share_mean"],
             agg["modal_share_l1"], agg["modal_share_l1_base"]))
    print("            体积加权：总 %.1f%%/%.1f%%  时均 %.1f%%/%.1f%%  扰动 %.1f%%/%.1f%%"
          % (100 * agg["w_relL2"], 100 * agg["w_relL2_base"],
             100 * agg["w_relL2_mean"], 100 * agg["w_relL2_mean_base"],
             100 * agg["w_relL2_anom"], 100 * agg["w_relL2_anom_base"]))

    # ---------------- 图 ----------------
    ref = "schism_2dv_r08" if "schism_2dv_r08" in maps else keys[0]
    fig, axs = plt.subplots(2, 2, figsize=(12.6, 8.2))

    # (a) 平均时间功率谱
    ax = axs[0, 0]
    fr = res[keys[0]]["freq"]
    for j, (nm, lab, st, c) in enumerate([(2, "真值 SCHISM", "-", "0.2"),
                                          (0, "U-Net 残差修正", "--", "tab:blue"),
                                          (1, "双线性基线", ":", "tab:gray")]):
        curve = np.mean([res[k]["psd"][j].mean(axis=(1, 2)) for k in keys], 0)
        ax.loglog(fr[1:], curve[1:], st, lw=1.7, color=c, label=lab)
    fM2 = 1 / 12.4206; nyq = 0.98 / (2 * res[keys[0]]["dt_h"])
    for lo, hi, c, nm in [(0.7 * fM2, 1.3 * fM2, "tab:orange", "M2"),
                          (1.7 * fM2, 2.3 * fM2, "tab:green", "M4"),
                          (2.5 * fM2, nyq, "tab:red", "高频")]:
        ax.axvspan(lo, hi, color=c, alpha=0.10)
        ax.text((lo * hi) ** 0.5, 0.05, nm, color=c, fontsize=8, ha="center",
                transform=ax.get_xaxis_transform())
    ax.set_xlabel("频率 / cph"); ax.set_ylabel(r"平均功率谱 / (m s$^{-1}$)$^2$·cph$^{-1}$")
    ax.set_title("(a) 时间功率谱：网络补出 M4 与高频段", fontsize=10)
    ax.legend(fontsize=8, frameon=False)

    # (b) 误差按物理成分拆开
    ax = axs[0, 1]
    comps = [("总场", "relL2", "relL2_base", "w_relL2", "w_relL2_base"),
             ("时均", "relL2_mean", "relL2_mean_base", "w_relL2_mean", "w_relL2_mean_base"),
             ("扰动", "relL2_anom", "relL2_anom_base", "w_relL2_anom", "w_relL2_anom_base"),
             ("LOW", "LOW_relL2", "LOW_relL2_base", None, None),
             ("M2", "M2_relL2", "M2_relL2_base", None, None),
             ("M4", "M4_relL2", "M4_relL2_base", None, None),
             ("HIGH", "HIGH_relL2", "HIGH_relL2_base", None, None)]
    xpos = np.arange(len(comps)); wd = 0.20
    vpu = [100 * agg[c[1]] for c in comps]; vbu = [100 * agg[c[2]] for c in comps]
    ax.bar(xpos - 1.5 * wd, vpu, wd, color="tab:blue", label="U-Net（未加权）")
    ax.bar(xpos - 0.5 * wd, vbu, wd, color="0.72", label="双线性（未加权）")
    vpw = [None if c[3] is None else 100 * agg[c[3]] for c in comps]
    vbw = [None if c[4] is None else 100 * agg[c[4]] for c in comps]
    idxw = [i for i, v in enumerate(vpw) if v is not None]
    ax.bar([xpos[i] + 0.5 * wd for i in idxw], [vpw[i] for i in idxw], wd,
           color="tab:blue", alpha=0.45, hatch="///", edgecolor="w", label="U-Net（体积加权）")
    ax.bar([xpos[i] + 1.5 * wd for i in idxw], [vbw[i] for i in idxw], wd,
           color="0.72", alpha=0.9, hatch="///", edgecolor="w", label="双线性（体积加权）")
    for i in range(len(comps)):
        ax.text(i - 1.5 * wd, vpu[i] + 0.2, "%.1f" % vpu[i], ha="center", fontsize=6.8)
        if vpw[i] is not None:
            ax.text(i + 0.5 * wd, vpw[i] + 0.2, "%.1f" % vpw[i], ha="center", fontsize=6.8, color="tab:blue")
    ax.axvline(2.5, color="0.8", lw=0.8, ls="--")
    ax.set_xticks(xpos); ax.set_xticklabels([c[0] for c in comps], fontsize=8.5)
    ax.set_ylabel("相对 L2 误差 / %")
    ax.set_title("(b) 误差拆分；斜纹=体积加权（物理口径）", fontsize=10)
    ax.legend(fontsize=6.8, frameon=False, ncol=2, loc="upper left")

    # (c) (x,z) 时间相关图
    ax = axs[1, 0]
    erm = errmaps[ref]; xk = meta[ref]["x_km"]; H = meta[ref]["H"]
    im = ax.pcolormesh(xk, np.arange(NZ), np.maximum(erm, 1e-3).T, cmap="magma",
                       norm=LogNorm(vmin=1e-3, vmax=0.2), shading="nearest")
    ax.set_xlabel("断面距离 / km"); ax.set_ylabel("层号（0=底）")
    ax.set_title("(c) %s 局部均方根误差（占全场 RMS 的比例）" % ref.replace("schism_2dv_", ""), fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)

    # (d) 垂向模态
    ax = axs[1, 1]
    m = 6
    sh_t = np.mean([res[k]["modal"]["share_truth"][:m] for k in keys], 0)
    sh_p = np.mean([res[k]["modal"]["share_pred"][:m] for k in keys], 0)
    sh_b = np.mean([res[k]["modal"]["share_base"][:m] for k in keys], 0)
    xp = np.arange(1, m + 1)
    ax.bar(xp - 0.27, sh_t, 0.27, label="真值", color="0.25")
    ax.bar(xp, sh_p, 0.27, label="U-Net", color="tab:blue")
    ax.bar(xp + 0.27, sh_b, 0.27, label="双线性", color="0.75")
    ax2 = ax.twinx()
    ax2.plot(xp, agg["modal_cc"], "o-", color="tab:red", ms=4, lw=1.2, label="模态系数相关")
    ax2.set_ylim(0, 1.05); ax2.set_ylabel("模态系数相关", color="tab:red")
    ax2.tick_params(axis="y", colors="tab:red")
    ax.set_xticks(xp); ax.set_xticklabels(["mode%d" % i for i in xp])
    ax.set_ylabel("垂向模态能量占比"); ax.set_ylim(0, max(sh_t.max(), sh_p.max()) * 1.3)
    ax.set_title("(d) 垂向模态能量分配（真值 EOF 基）", fontsize=10)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, frameon=False, loc="upper right")

    fig.suptitle("CELT 残差网络的频段-模态评估（留一模型，全窗口 96 h）", fontsize=11.5)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(R, "band_metrics%s.png" % a.suffix), dpi=170, bbox_inches="tight")
    fig.savefig(os.path.join(R, "band_metrics%s.pdf" % a.suffix), bbox_inches="tight")
    print("已保存 results/band_metrics%s.json / .png / _maps.npz" % a.suffix)


if __name__ == "__main__":
    main()
