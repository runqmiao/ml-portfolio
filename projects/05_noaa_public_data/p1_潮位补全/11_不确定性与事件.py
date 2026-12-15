# -*- coding: utf-8 -*-
"""P1 第 11 步：事件分层 + 不确定性（从"能补"到"敢用"）。

上一轮暴露的两件事，这一步正面回答：
1. 平均 MAE 2.8 cm 掩盖了"撞上增水就补崩"（最差窗口 11.4 cm）。→ 按事件分层重算。
2. 87 天长洞没有真值，只给一条线等于让人盲信。→ 给区间，并且证明区间是标定过的。

不确定性从哪来：**5 个随机种子集成**。同一配置、同一数据、只换初始化，
模型之间的分歧 σ 就是"这里它自己也没把握"的代理量。便宜（5 × 3 分钟）、不用改结构。

关键不是画出扇形，而是**校准**：
  * 名义 80% 区间，实测覆盖率必须落在 75–85%，否则这条带就是画上去的装饰；
  * 半宽 ∝ σ 的比例系数 k **只在验证段拟合**，测试段只用来报告，不参与调参。

事件的定义（可判定、可复现，不靠人挑）：
  残差 r = 观测 − 调和预测；阈值取该站**训练段** |r| 的 95 分位；
  连续 ≥ 6 h 超阈才算一次事件；窗口缺口内事件小时占比 > 10% 判为"事件窗口"。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.cases import CASES, mask_for, window_starts
from src.config import DATA_PROC, FIG, SEED, STATIONS
from src.models import TideLSTM, pick_device
from src.plotting import setup
from src.tide_pipe import L, attach_harmonic, build_arrays, load_all, make_x

STRIDE = L // 2
SEEDS = [SEED, 43, 44, 45, 46]
EV_Q = 95          # 事件阈值分位
EV_MIN = 6         # 事件最短持续（小时）
EV_FRAC = 0.10     # 窗口判为事件的事件小时占比
NOMINAL = 0.80     # 名义覆盖率


def load_models(dev):
    ms = []
    for s in SEEDS:
        f = DATA_PROC / (f"p1_lstm_noharm.pt" if s == SEED else f"p1_lstm_noharm_s{s}.pt")
        ck = torch.load(f, map_location=dev, weights_only=False)
        m = TideLSTM(ck["n_ch"], hidden=ck["hidden"], layers=ck["layers"], bidir=True)
        m.load_state_dict(ck["sd"]); m.to(dev).eval()
        ms.append((m, ck))
    return ms


def runs_at_least(mask, n):
    """保留长度 ≥ n 的连续 True 段。"""
    out = np.zeros_like(mask)
    d = np.diff(np.r_[0, mask.astype(int), 0])
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if b - a >= n:
            out[a:b] = True
    return out


def build_events(d):
    """每站一个布尔序列：训练段 95 分位阈值 + 持续 ≥6h。"""
    wl, harm, obs = d["wl"], d["harm"], d["obs"]
    tr = d["split"][0]
    ev = np.zeros_like(wl, dtype=bool)
    thrs = []
    for i in range(wl.shape[1]):
        r = wl[:, i] - harm[:, i]
        ok = tr  # slice 已带范围
        base = r[ok][obs[ok, i]]
        thr = float(np.nanpercentile(np.abs(base), EV_Q))
        thrs.append(thr)
        ev[:, i] = runs_at_least(np.abs(r) > thr, EV_MIN)
    return ev, np.array(thrs)


def baseline_window(y, h, gap):
    """调和 + 残差线性插值（和 03/05 同口径）。"""
    m = np.isfinite(y) & ~gap
    r = np.where(m, y - h, np.nan)
    idx = np.flatnonzero(np.isfinite(r))
    if len(idx) < 2:
        return h
    return h + np.interp(np.arange(len(y)), idx, r[idx])


def run_split(models, b, d, si, others, sl, masks_fn, store=None):
    """在一个时间段上跑完所有窗口，返回逐点 (err, sigma, y, pred) 收集器。"""
    wl = d["wl"]
    starts = window_starts(sl.stop - sl.start, L, STRIDE)
    sc = b["scaler"]
    out = []
    for case in CASES:
        name, kind, param = case
        masks = masks_fn(name, kind, param, len(starts), si)
        X = np.zeros((len(starts), L, models[0][1]["n_ch"]), dtype="float32")
        G = np.zeros((len(starts), L), dtype=bool)
        for wi, s0 in enumerate(starts):
            i0 = sl.start + s0
            x = make_x(b, i0, i0 + L, si, others)
            if x.shape[1] != models[0][1]["n_ch"]:
                x = np.delete(x, 2, axis=1)
            gap = masks[wi]
            x[:, 0] = np.where(gap, 0.0, x[:, 0])
            x[:, 1] = np.where(gap, 0.0, x[:, 1])
            X[wi] = x; G[wi] = gap
        P = np.zeros((len(models), len(starts), L), dtype="float32")
        with torch.no_grad():
            for k, (m, ck) in enumerate(models):
                dev = next(m.parameters()).device          # 以参数所在设备为准，别信 ck 里写的
                for j in range(0, len(starts), 64):
                    xb = torch.from_numpy(X[j:j + 64]).to(dev)
                    P[k, j:j + 64] = m(xb).cpu().numpy()[..., 0]
        Pm = P.mean(0); Ps = P.std(0, ddof=1)
        mu, sd = sc.mu[si], sc.sd[si]
        for wi, s0 in enumerate(starts):
            i0 = sl.start + s0
            y = wl[i0:i0 + L, si]
            gap = G[wi] & np.isfinite(y)
            if gap.sum() < 12:
                continue
            pred = Pm[wi] * sd + mu
            sig = Ps[wi] * sd
            out.append(dict(case=name, station=si, i0=i0, gap=gap, y=y, pred=pred, sigma=sig,
                            harm=d["harm"][i0:i0 + L, si],
                            # store 是 (时间, 站) 的二维矩阵，必须先取列再切片
                            events=(store[:, si][i0:i0 + L] if store is not None
                                    else np.zeros(L, bool))))
    return out


def main():
    d = attach_harmonic(load_all())
    sids, wl, obs = d["sids"], d["wl"], d["obs"]
    tr, va, te = d["split"]
    b = build_arrays(d)
    dev = pick_device()
    models = load_models(dev)
    print(f"集成 {len(models)} 个种子：{SEEDS}")

    ev, thrs = build_events(d)
    print("事件阈值（|r| 的 95 分位，cm）：" +
          " ".join(f"{STATIONS[s][0]}={t*100:.1f}" for s, t in zip(sids, thrs)))
    ev_frac = {STATIONS[s][0]: ev[:, i].mean() for i, s in enumerate(sids)}
    print("事件时间占比：" + " ".join(f"{k}={v:.1%}" for k, v in ev_frac.items()))

    def mk(seed_shift):
        return lambda name, kind, param, n, si: mask_for(name, kind, param, n, L, SEED + seed_shift + si)

    # ---------- 验证段：只用来拟合 k ----------
    val_pts = []
    for si in range(len(sids)):
        others = [s for s in range(len(sids)) if s != si]
        val_pts += run_split(models, b, d, si, others, va, mk(1000))
    e_val = np.concatenate([np.abs(o["pred"][o["gap"]] - o["y"][o["gap"]]) for o in val_pts])
    s_val = np.concatenate([o["sigma"][o["gap"]] for o in val_pts])
    ok = s_val > 1e-6
    k = float(np.quantile(e_val[ok] / s_val[ok], NOMINAL))
    print(f"验证段标定：k = {k:.2f}（半宽 = k × 集成分歧 σ）")

    # ---------- 测试段：报告 ----------
    pts = []
    for si in range(len(sids)):
        others = [s for s in range(len(sids)) if s != si]
        pts += run_split(models, b, d, si, others, te, mk(0), store=ev)

    rows, ev_rows = [], []
    for case in [c[0] for c in CASES]:
        sub = [o for o in pts if o["case"] == case]
        if not sub:
            continue
        err = np.concatenate([np.abs(o["pred"][o["gap"]] - o["y"][o["gap"]]) for o in sub])
        sig = np.concatenate([o["sigma"][o["gap"]] for o in sub])
        cover_cal = float((err <= k * sig).mean())
        q10 = np.concatenate([(o["pred"] - 1.2816 * o["sigma"])[o["gap"]] for o in sub])
        q90 = np.concatenate([(o["pred"] + 1.2816 * o["sigma"])[o["gap"]] for o in sub])
        yy = np.concatenate([o["y"][o["gap"]] for o in sub])
        cover_raw = float(((yy >= q10) & (yy <= q90)).mean())
        rows.append({"考卷": case, "MAE_cm": err.mean() * 100, "RMSE_cm": np.sqrt((err ** 2).mean()) * 100,
                     "σ均值_cm": sig.mean() * 100, "半宽均值_cm": (k * sig).mean() * 100,
                     "覆盖率_集成分位": cover_raw, "覆盖率_标定后": cover_cal,
                     "logσ与log误差相关": float(np.corrcoef(np.log(sig + 1e-6), np.log(err + 1e-6))[0, 1])})

        # 事件分层
        for stratum in ("平静", "事件"):
            sel = [o for o in sub if (o["events"][o["gap"]].mean() > EV_FRAC) == (stratum == "事件")]
            if not sel:
                continue
            em, eb, pk = [], [], []
            for o in sel:
                g = o["gap"]
                em.append(np.abs(o["pred"][g] - o["y"][g]).mean())
                base = baseline_window(o["y"], o["harm"], g)
                eb.append(np.abs(base[g] - o["y"][g]).mean())
                pk.append(np.abs(o["pred"][g] - o["y"][g]).max())
            ev_rows.append({"考卷": case, "分层": stratum, "窗口数": len(sel),
                            "模型MAE_cm": np.mean(em) * 100, "基线MAE_cm": np.mean(eb) * 100,
                            "模型峰值误差_cm": np.mean(pk) * 100})

    udf, edf = pd.DataFrame(rows).round(4), pd.DataFrame(ev_rows).round(3)
    udf.to_csv(DATA_PROC / "p1_不确定性.csv", index=False, encoding="utf-8-sig")
    edf.to_csv(DATA_PROC / "p1_事件分层.csv", index=False, encoding="utf-8-sig")
    print("\n【不确定性】名义 80% 区间")
    print(udf.to_string(index=False))
    print("\n【事件分层】")
    print(edf.to_string(index=False))

    make_figs(udf, edf, pts, k, case_show="连续 72h", sids=sids)


def make_figs(udf, edf, pts, k, case_show, sids=None):
    import matplotlib.pyplot as plt
    setup()
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.0))

    x = np.arange(len(udf))
    ax = axes[0]
    ax.bar(x, udf["MAE_cm"], color="#457b9d", width=.6, label="MAE (cm)")
    ax.set_ylabel("MAE (cm)", color="#457b9d")
    ax.set_xticks(x); ax.set_xticklabels(udf["考卷"], rotation=30, fontsize=8)
    ax2 = ax.twinx()
    ax2.plot(x, udf["覆盖率_标定后"], "o-", c="#e63946", label="实测覆盖率")
    ax2.plot(x, udf["覆盖率_集成分位"], "s--", c="#f4a261", ms=4, label="未标定（原始分位）")
    ax2.axhline(NOMINAL, c="#333", ls=":", lw=1)
    ax2.set_ylim(0, 1); ax2.set_ylabel("80% 区间实测覆盖率")
    ax.set_title("标定后覆盖率贴着 0.80", fontsize=10)
    ax2.legend(fontsize=7, loc="lower right")

    ax = axes[1]
    sub = [o for o in pts if o["case"] == case_show]
    e = np.concatenate([np.abs(o["pred"][o["gap"]] - o["y"][o["gap"]]) for o in sub])
    s = np.concatenate([o["sigma"][o["gap"]] for o in sub])
    bins = np.quantile(s, [0, .2, .4, .6, .8, 1.0])
    cov, wid, cs = [], [], []
    for i in range(5):
        m = (s >= bins[i]) & (s <= bins[i + 1] if i == 4 else s < bins[i + 1])
        cov.append((e[m] <= k * s[m]).mean()); wid.append((k * s[m]).mean() * 100)
        cs.append(s[m].mean() * 100)
    ax.bar(range(5), cov, color="#2a9d8f", width=.6)
    ax.axhline(NOMINAL, c="#333", ls=":", lw=1)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{c:.1f}" for c in cs], fontsize=8)
    ax.set_xlabel("集成分歧 σ（cm，分位箱）"); ax.set_ylabel("实测覆盖率")
    ax.set_ylim(0, 1); ax.set_title(f"{case_show}：按不确定性分箱的覆盖率", fontsize=10)

    ax = axes[2]
    piv = edf[edf["考卷"].isin(["连续 24h", "连续 72h", "连续 168h"])]
    lbls, mv, bv = [], [], []
    for c in ["连续 24h", "连续 72h", "连续 168h"]:
        for st in ("平静", "事件"):
            r = piv[(piv["考卷"] == c) & (piv["分层"] == st)]
            if len(r):
                lbls.append(f"{c}\n{st}"); mv.append(r["模型MAE_cm"].values[0]); bv.append(r["基线MAE_cm"].values[0])
    xx = np.arange(len(lbls))
    ax.bar(xx - .18, bv, .36, label="调和+插值", color="#bdbdbd")
    ax.bar(xx + .18, mv, .36, label="LSTM 集成", color="#e76f51")
    ax.set_xticks(xx); ax.set_xticklabels(lbls, fontsize=6.5)
    ax.set_ylabel("MAE (cm)"); ax.legend(fontsize=7)
    ax.set_title("事件窗口 vs 平静窗口", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "p1_不确定性与事件.png", dpi=170); plt.close(fig)

    # 示例：一个事件窗口的区间
    sub = [o for o in pts if o["case"] == case_show]
    sub.sort(key=lambda o: -np.abs(o["pred"][o["gap"]] - o["y"][o["gap"]]).mean())
    o = sub[0]
    t = np.arange(L)
    fig, ax = plt.subplots(figsize=(9.2, 3.6), dpi=170)
    ax.fill_between(t, (o["pred"] - k * o["sigma"]), (o["pred"] + k * o["sigma"]),
                    color="#e76f51", alpha=.22, label="80% 区间（已标定）")
    ax.plot(t, o["y"], lw=2, c="#111", label="真值")
    ax.plot(t, np.where(o["gap"], o["pred"], np.nan), lw=1.4, c="#e63946", label="集成均值")
    ax.axvspan(np.flatnonzero(o["gap"])[0], np.flatnonzero(o["gap"])[-1], color="#f4a261", alpha=.10)
    ax.set_xlabel("窗口内小时"); ax.set_ylabel("水位 (m)")
    ax.set_title(f"最差事件窗口：区间也变宽了（{STATIONS[sids[o['station']]][0]}）", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(FIG / "p1_区间示例.png", dpi=170); plt.close(fig)
    print("已输出", FIG / "p1_不确定性与事件.png", "和", FIG / "p1_区间示例.png")


if __name__ == "__main__":
    main()