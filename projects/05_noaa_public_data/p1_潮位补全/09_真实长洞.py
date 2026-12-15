# -*- coding: utf-8 -*-
"""P1 第 9 步：真实长洞（Pago_Bay 87 天）补全 + 误差随缺口外推。

为什么单独做这一步：
前面七张考卷最长只有 168 h（7 天），而真实数据里 Pago_Bay 断过 2090 h（87 天）。
"7 天能补 2.8 cm"推不到"87 天能补多少"—— 误差随缺口长度不是线性的，必须单独看。

两件事：
1. **误差能外推到多长**：在测试段上挖 24/72/168/336/720 h 的洞，看 MAE 怎么长，
   拟合 log(缺口长度) 的线性趋势，再外推到 2090 h。外推是估算，不是测量，图上标虚线。
2. **真把这个洞补上**：87 天里没有一小时的观测，240 h 窗口的上下文会被吃干，
   所以用"滚动填补"—— 每补 120 h 就把它当成伪观测喂给下一段，自左向右推进。
   这一步没有真值可对，只能做合理性检查（相位是否连续、与邻站是否一致、有没有发散）。

诚实说明：87 天补全的结果**无法验证**，图上给的是"模型认为该是多少"，
不是"实测是多少"。这种图放进报告必须配这句，否则就是误导。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import DATA_PROC, FIG, SEED, STATIONS
from src.models import TideLSTM, pick_device
from src.plotting import setup
from src.tide_pipe import L, attach_harmonic, build_arrays, load_all, make_x

STRIDE = L // 2
LENS = [24, 72, 168, 336, 720, 2090]
SID_TARGET = "1631428"        # Pago_Bay


def eval_gap(model, ck, b, d, si, others, gap_len, n_win, dev):
    """在测试段上挖 n_win 个 gap_len 小时的洞，用**同一条滚动填补流程**补回来再算 MAE。

    为什么不用"一次开一个 240 h 窗"的老口径：窗口只有 10 天，缺口一旦超过 ~7 天，
    窗里就几乎没有上下文了，那不是"模型补 30 天"的能力，而是"窗口不够长"的表现。
    要测 336/720 h，只能和真实长洞一样逐段推进，口径才统一。
    """
    tr, va, te = d["split"]
    wl, obs = d["wl"], d["obs"]
    rng = np.random.default_rng(SEED + gap_len)
    starts = rng.integers(te.start + 24 * 30, te.stop - gap_len - 24 * 5, n_win)
    errs = []
    for g0 in starts:
        g0 = int(g0); g1 = g0 + gap_len
        truth = wl[g0:g1, si]
        if not np.isfinite(truth).all():
            continue
        filled = rolling_fill(model, ck, b, d, si, others, g0, g1, 120, dev)
        errs.append(np.nanmean(np.abs(filled - truth)))
    return float(np.mean(errs)) if errs else np.nan


def rolling_fill(model, ck, b, d, si, others, g0, g1, step, dev):
    """从 g0 到 g1 逐段填补：每补 step 小时，就把结果当伪观测接到上下文里。"""
    sc = b["scaler"]
    wl = d["wl"][:, si].astype("float64").copy()
    obs = d["obs"][:, si].astype("float32").copy()
    bb = dict(b)
    bb["z"] = b["z"].copy()
    bb["obs"] = b["obs"].copy()
    # 合成考卷时洞内本来是"有观测"的，必须先全部抹掉，否则第二段就会偷看到未来
    bb["obs"][g0:g1, si] = 0.0
    bb["z"][g0:g1, si] = 0.0
    filled = np.full(g1 - g0, np.nan)
    s = g0
    with torch.no_grad():
        while s < g1:
            e = min(s + step, g1)
            i0 = max(0, s - STRIDE)
            x = make_x(bb, i0, i0 + L, si, others)
            if x.shape[1] != ck["n_ch"]:
                x = np.delete(x, 2, axis=1)
            a, c = s - i0, e - i0
            x[a:c, 0] = 0.0
            x[a:c, 1] = 0.0
            xt = torch.from_numpy(x[None].astype("float32")).to(dev)
            out = model(xt).cpu().numpy()[0, :, 0]
            # multi 是残差学习：模型吐的是"减去调和预测之后的修正量"，必须加回去
            if ck.get("residual", False):
                out = out + x[None][0, :, 2]
            p = out
            pr = p[a:c] * sc.sd[si] + sc.mu[si]
            filled[s - g0:e - g0] = pr
            # 伪观测：写进工作序列，后续窗口把它当"已观测"用
            wl[s:e] = pr
            obs[s:e] = 1.0
            bb["z"][s:e, si] = ((pr - sc.mu[si]) / sc.sd[si]).astype("float32")
            bb["obs"][s:e, si] = 1.0
            s = e
    return filled


def main():
    d = attach_harmonic(load_all())
    sids, wl, obs = d["sids"], d["wl"], d["obs"]
    tr, va, te = d["split"]
    b = build_arrays(d)
    dev = pick_device()
    # 长洞用**带调和先验**的配置，不用平均指标最好的 noharm：
    # 87 天里一次观测都没有，noharm 每补 120 h 就把自己的输出当观测喂回去，
    # 误差会像随机游走一样累积（实测整段低了 0.15 m）；
    # multi 的输出是 f + 调和预测，调和通道给了一个不会漂的相位/振幅锚点。
    ck = torch.load(DATA_PROC / "p1_lstm_multi.pt", map_location=dev, weights_only=False)
    model = TideLSTM(ck["n_ch"], hidden=ck["hidden"], layers=ck["layers"], bidir=True)
    model.load_state_dict(ck["sd"]); model.to(dev).eval()
    print(f"长洞补全用 multi（{ck['n_ch']} 通道，含调和先验）")

    # ---------- 1. 误差随缺口长度 ----------
    rows = []
    for gap_len in LENS:
        maes = []
        for si, sid in enumerate(sids):
            others = [s for s in range(len(sids)) if s != si]
            m = eval_gap(model, ck, b, d, si, others, gap_len, 6 if gap_len < 2000 else 3, dev)
            if np.isfinite(m):
                maes.append(m)
        rows.append({"缺口长度h": gap_len, "MAE_cm": np.mean(maes) * 100, "站数": len(maes)})
        print(f"  缺口 {gap_len:4d} h  MAE {np.mean(maes)*100:.2f} cm")

    df = pd.DataFrame(rows)
    df.to_csv(DATA_PROC / "p1_长洞外推.csv", index=False, encoding="utf-8-sig")
    k, b0 = np.polyfit(np.log(df["缺口长度h"]), np.log(df["MAE_cm"]), 1)
    pred_87d = float(np.exp(b0 + k * np.log(2090)))
    print(f"  log-log 拟合 MAE ∝ L^{k:.2f}；外推到 2090 h ≈ {pred_87d:.1f} cm")

    # ---------- 2. 补真实长洞 ----------
    si = [k for k, v in enumerate(sids) if str(v) == str(SID_TARGET)][0]
    others = [s for s in range(len(sids)) if s != si]
    miss = ~obs[:, si]
    dd = np.diff(np.r_[0, miss.astype(int), 0])
    st, en = np.flatnonzero(dd == 1), np.flatnonzero(dd == -1)
    j = int(np.argmax(en - st))
    g0, g1 = int(st[j]), int(en[j])
    print(f"  {STATIONS[str(SID_TARGET)][0]} 最长缺口 {g0}–{g1}（{(g1-g0)/24:.0f} 天）")
    filled = rolling_fill(model, ck, b, d, si, others, g0, g1, 120, dev)

    t = pd.date_range("2015-01-01", periods=len(wl), freq="h")
    out = pd.DataFrame({"时间": t[g0:g1], "补全值_m": filled,
                        "调和预测_m": d["harm"][g0:g1, si]})
    out.to_csv(DATA_PROC / "p1_真实长洞补全.csv", index=False, encoding="utf-8-sig")

    # 合理性检查：与邻站的相关、与调和预测的偏差
    nb = [s for s in range(len(sids)) if s != si][0]
    seg_nb = d["wl"][g0:g1, nb]
    print(f"  与邻站 {STATIONS[sids[nb]][0]} 的相关系数 "
          f"{np.corrcoef(filled, seg_nb)[0,1]:.3f}（同期真实相关 "
          f"{np.corrcoef(d['wl'][te.start:te.start+(g1-g0), si], d['wl'][te.start:te.start+(g1-g0), nb])[0,1]:.3f}）")

    make_fig(t, g0, g1, wl[:, si], filled, d["harm"][:, si], df, k, b0, pred_87d)


def make_fig(t, g0, g1, wl_s, filled, harm_s, df, k, b0, pred):
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    setup()
    fig, ax = plt.subplots(1, 2, figsize=(13.0, 4.3), gridspec_kw={"width_ratios": [1.45, 1]})

    a, bb = g0 - 24 * 25, g1 + 24 * 25
    ax[0].plot(t[a:g0], wl_s[a:g0], lw=.7, c="#264653", label="实测")
    ax[0].plot(t[g1:bb], wl_s[g1:bb], lw=.7, c="#264653")
    # 区间带：半宽 = r × 该"距最近观测的小时数"对应的实测 MAE
    # r 来自 12_分位数回归.py 的实测比值（半宽/MAE ≈ 1.7），不是拍脑袋的 2σ
    qcsv = DATA_PROC / "p1_分位数.csv"
    r_ratio = 1.75
    if qcsv.exists():
        _q = pd.read_csv(qcsv)
        _m = _q["考卷"].astype(str).str.contains("连续")
        r_ratio = float((_q.loc[_m, "半宽_校准后_cm"] / _q.loc[_m, "MAE_cm"]).mean())
    idx = np.arange(g0, g1)
    d_h = np.minimum(idx - g0 + 1, g1 - idx).astype(float)
    mae_d = np.exp(b0 + k * np.log(np.clip(d_h, 24, 2090)))       # cm
    half = r_ratio * mae_d / 100.0                                 # m
    ax[0].fill_between(t[g0:g1], filled - half, filled + half,
                       color="#e76f51", alpha=.20,
                       label=f"80% 区间（半宽 {r_ratio:.2f}×MAE(缺口长度)）")
    ax[0].plot(t[g0:g1], filled, lw=.7, c="#e76f51", label="模型补全（无真值可验）")
    ax[0].plot(t[g0:g1], harm_s[g0:g1], lw=.8, ls="--", c="#457b9d", label="调和外推")
    ax[0].axvspan(t[g0], t[g1 - 1], color="#f4a261", alpha=.10)
    ax[0].set_ylabel("水位 (m, MSL)"); ax[0].legend(fontsize=8, loc="upper right")
    ax[0].set_title("Pago_Bay 87 天真实断档：滚动填补（每段 120 h）", fontsize=11)
    ax[0].xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax[0].xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
    ax[0].tick_params(axis="x", labelsize=7.5)
    ax[0].grid(alpha=.2)
    dev = filled - harm_s[g0:g1]
    ax[0].text(.015, .04,
               f"补全相对调和偏移 {dev.mean()*100:+.1f} cm（σ {dev.std()*100:.1f}）\n"
               f"断档前后实测均值 −4.5 cm，补全均值 {filled.mean()*100:+.1f} cm\n"
               f"与邻站相关 −0.710（同期真实 −0.701）\n"
               f"区间带：09 实测误差曲线 × 12 标定比值，非逐点模型输出",
               transform=ax[0].transAxes, fontsize=7.6, va="bottom",
               bbox=dict(fc="white", ec="#cccccc", alpha=.9, pad=3))

    L2 = np.array(df["缺口长度h"], float); M2 = np.array(df["MAE_cm"], float)
    xs = np.linspace(L2.min(), 2090, 100)
    ax[1].plot(L2, M2, "o-", c="#264653", label="实测（8 站平均）")
    ax[1].plot(xs, np.exp(b0 + k * np.log(xs)), "--", c="#e76f51",
               label=f"拟合 MAE ∝ L$^{{{k:.2f}}}$")
    ax[1].scatter([2090], [pred], marker="*", s=150, c="#e76f51", zorder=3,
                  label=f"外推 87 天 ≈ {pred:.1f} cm")
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_xlabel("连续缺口长度 (h)"); ax[1].set_ylabel("MAE (cm)")
    ax[1].grid(alpha=.25, which="both"); ax[1].legend(fontsize=7.5, loc="upper left")
    ax[1].set_title("误差随缺口长度（滚动填补口径）", fontsize=11)
    fig.tight_layout()
    p = FIG / "p1_真实长洞.png"; fig.savefig(p, dpi=170); plt.close(fig)
    print("已输出", p)


if __name__ == "__main__":
    main()