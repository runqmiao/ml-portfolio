# -*- coding: utf-8 -*-
"""P1 第 26 步：大尺度信号接进模型，到底有没有把误差压下来？（3.19）

判据（3.18 定下的那条）：**同口径 2×2 对照里 MAE 至少降 2%**，否则不算赢。
这一轮只比"有没有大尺度通道"，其余全部固定：同 seed、同窗口、同缺口、同 40 epoch。

两个对照：
  A. 8 站组：noharm → noharm_basin（邻站水位已经在，看大尺度还能不能加分）
  B. 单站组：single_nh → single_basin（没有邻站时，大尺度信号能不能顶上来）

产出：p1_大尺度模型检验.csv、figures/p1_大尺度检验.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.cases import mask_for, window_starts
from src.config import DATA_PROC, FIG, SEED, STATIONS
from src.models import TideLSTM, pick_device
from src.plotting import setup
from src.tide_pipe import L, attach_basin, attach_harmonic, build_arrays, load_all, make_x

PAIRS = [("noharm", "noharm_basin"), ("single_nh", "single_basin")]
CASES = [("随机 5%", "rand", 0.05), ("连续 24h", "block", 24),
         ("连续 72h", "block", 72), ("连续 168h", "block", 168)]
STRIDE = L // 2
LBL = {"noharm": "8 站（无大尺度）", "noharm_basin": "8 站 + 大尺度",
       "single_nh": "单站（无大尺度）", "single_basin": "单站 + 大尺度"}


def _flags(ck):
    """老检查点没有 use_* 字段（第一版 04 没存），只能按 mode 名反推，别默认 True。"""
    m = ck["mode"]
    return (ck.get("use_harm", m in ("multi", "single", "causal")),
            ck.get("use_sp", m in ("noharm_sp", "single_sp")),
            ck.get("use_basin", m in ("noharm_basin", "single_basin")))


def load(mode, dev):
    f = DATA_PROC / f"p1_lstm_{mode}.pt"
    if not f.exists():
        print(f"  缺 {f.name}，跳过")
        return None
    ck = torch.load(f, map_location=dev, weights_only=False)
    m = TideLSTM(ck["n_ch"], hidden=ck["hidden"], layers=ck["layers"], bidir=True)
    m.load_state_dict(ck["sd"])
    return m.to(dev).eval(), ck


@torch.no_grad()
def infer(model, ck, b, si, starts, masks, mu, sd, dev):
    S = b["z"].shape[1]
    others = [] if ck["mode"].startswith("single") else [s for s in range(S) if s != si]
    use_harm, use_sp, use_basin = _flags(ck)
    outs = []
    for wi, s0 in enumerate(starts):
        x = make_x(b, s0, s0 + L, si, others, use_harm=use_harm,
                   use_sp=use_sp, use_basin=use_basin)
        assert x.shape[1] == ck["n_ch"], f"{ck['mode']}: {x.shape[1]} vs {ck['n_ch']}"
        g = masks[wi]
        x[g, 0] = 0.0
        x[g, 1] = 0.0
        p = model(torch.from_numpy(x[None].astype("float32")).to(dev))
        if ck.get("residual", use_harm):
            p = p + torch.from_numpy(x[None, :, 2:3].astype("float32")).to(dev)
        outs.append(p[0, :, 0].cpu().numpy() * sd[si] + mu[si])
    return np.array(outs)


def main():
    d = load_all()
    d = attach_harmonic(d)
    tr, va, te = d["split"]
    wl, obs = d["wl"], d["obs"]
    # 测试段窗口：注意这里直接给绝对下标，省掉 05 里 te.start+ 的偏移
    starts = [te.start + s for s in window_starts(te.stop - te.start, L, STRIDE)]
    mu = np.nanmean(np.where(obs[tr], wl[tr], np.nan), axis=0)
    sd = np.nanstd(np.where(obs[tr], wl[tr], np.nan), axis=0)
    sd[sd < 1e-6] = 1.0

    dev = pick_device()
    models = {}
    for pair in PAIRS:
        for mode in pair:
            r = load(mode, dev)
            if r:
                models[mode] = r
        # 视觉检查：单站模型必须不带邻站通道，否则对照失效

    # 大尺度通道只在需要时挂（不带 basin 的模型不能看到它）
    b0 = build_arrays(d)
    d = attach_basin(d)
    b1 = build_arrays(d)

    rows = []
    for si, sid in enumerate(d["sids"]):
        for cname, kind, param in CASES:
            masks = mask_for(cname, kind, param, len(starts), L, SEED + si)
            for mode, (model, ck) in models.items():
                b = b1 if _flags(ck)[2] else b0
                pred = infer(model, ck, b, si, starts, masks, mu, sd, dev)
                errs = []
                for wi, s0 in enumerate(starts):
                    truth = wl[s0:s0 + L, si]
                    ok = masks[wi] & np.isfinite(truth)
                    errs.append(np.abs(pred[wi][ok] - truth[ok]))
                rows.append({"站": STATIONS[sid][0], "考卷": cname, "方法": mode,
                             "MAE_cm": float(np.mean(np.concatenate(errs))) * 100})
        print(f"  {STATIONS[sid][0]} 完成", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(DATA_PROC / "p1_大尺度模型检验.csv", index=False, encoding="utf-8-sig")
    piv = df.groupby(["考卷", "方法"])["MAE_cm"].mean().unstack()
    piv = piv.reindex([c[0] for c in CASES])
    print("\n8 站平均 MAE (cm)")
    print(piv.round(2).to_string())
    for a_, b_ in PAIRS:
        if a_ in piv and b_ in piv:
            print(f"{a_} → {b_}：", ((piv[b_] / piv[a_] - 1) * 100).round(1).to_dict())

    setup()
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.2), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    x = np.arange(len(piv)); w = .2
    cols = {"noharm": "#8d99ae", "noharm_basin": "#6d597a",
            "single_nh": "#a8c5b5", "single_basin": "#2a9d8f"}
    for k, m in enumerate(["noharm", "noharm_basin", "single_nh", "single_basin"]):
        if m in piv:
            ax.bar(x + (k - 1.5) * w, piv[m], w, color=cols[m], label=LBL[m])
    ax.set_xticks(x); ax.set_xticklabels(piv.index, fontsize=8)
    ax.set_ylabel("MAE (cm)"); ax.grid(alpha=.22, axis="y"); ax.legend(fontsize=7.5)
    ax.set_title("加了大尺度通道后：两组都变差（8 站 +7~20%，单站 +5~49%）", fontsize=10)

    ax = axes[1]
    for k, (a_, b_) in enumerate(PAIRS):
        if a_ not in df["方法"].values or b_ not in df["方法"].values:
            continue
        sub = df[df["考卷"] == "连续 168h"].pivot(index="站", columns="方法", values="MAE_cm")
        sub = sub.reindex([STATIONS[s][0] for s in d["sids"]])
        off = (k - .5) * .38
        ax.barh(np.arange(len(sub)) + off, (sub[b_] / sub[a_] - 1) * 100, .38,
                color=cols[b_], label=f"{LBL[b_]} vs {LBL[a_]}")
    ax.axvline(0, c="k", lw=.9); ax.axvline(-2, ls="--", lw=.9, c="#e63946")
    ax.text(-2.2, len(d["sids"]) - .2, "判据 -2%", fontsize=7, color="#e63946", ha="right")
    ax.set_yticks(np.arange(len(d["sids"])))
    ax.set_yticklabels([STATIONS[s][0] for s in d["sids"]], fontsize=7.5)
    ax.invert_yaxis(); ax.set_xlabel("168 h 考卷 MAE 变化 (%)")
    ax.grid(alpha=.22, axis="x"); ax.legend(fontsize=7)
    ax.set_title("逐站：168 h 洞全部变差，Apra 最惨（+51%/+59%）", fontsize=10)
    fig.tight_layout()
    p = FIG / "p1_大尺度检验.png"; fig.savefig(p, dpi=170); plt.close(fig)
    print("已输出", p)


if __name__ == "__main__":
    main()