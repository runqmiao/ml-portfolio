# -*- coding: utf-8 -*-
"""P1 第 10 步：逐窗诊断——"看着都对"和"其实差在哪"。

起因：补全对比图（p1_补全对比.png）单看确实很漂亮，曲线几乎重合。
但那是**挑出来的一个窗口**，而且是平均表现。人会不自觉地把"这一张好看"当成"整体很好"。

所以这里把 864 个测试窗口逐窗算 MAE，挑出最好的 5% 和最差的 5% 放在一起画：
同一张图、同一个模型、同样的 72 h 缺口，一个 1 cm 一个 8 cm。
差别不在"拟合得好不好"，而在**缺口里有没有赶上台风/增水**——
平时缺口里全是潮汐，谁都补得准；一旦撞上事件，误差立刻翻几倍。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.cases import mask_for, window_starts
from src.config import DATA_PROC, FIG, SEED, STATIONS
from src.models import TideLSTM, pick_device
from src.plotting import setup
from src.tide_pipe import L, attach_harmonic, build_arrays, load_all, make_x

STRIDE = L // 2
CASE = "连续 72h"


def main():
    d = attach_harmonic(load_all())
    sids, wl = d["sids"], d["wl"]
    tr, va, te = d["split"]
    b = build_arrays(d)
    dev = pick_device()
    ck = torch.load(DATA_PROC / "p1_lstm_noharm.pt", map_location=dev, weights_only=False)
    model = TideLSTM(ck["n_ch"], hidden=ck["hidden"], layers=ck["layers"], bidir=True)
    model.load_state_dict(ck["sd"]); model.to(dev).eval()

    starts = window_starts(te.stop - te.start, L, STRIDE)
    sc = b["scaler"]
    rows = []
    for si, sid in enumerate(sids):
        others = [s for s in range(len(sids)) if s != si]
        masks = mask_for(CASE, "block", 72, len(starts), L, SEED + si)
        for wi, s0 in enumerate(starts):
            i0 = te.start + s0
            x = make_x(b, i0, i0 + L, si, others)
            if x.shape[1] != ck["n_ch"]:
                x = np.delete(x, 2, axis=1)
            gap = masks[wi]
            xt = x.copy()
            xt[:, 0] = np.where(gap, 0.0, xt[:, 0])
            xt[:, 1] = np.where(gap, 0.0, xt[:, 1])
            with torch.no_grad():
                p = model(torch.from_numpy(xt[None].astype("float32")).to(dev)).cpu().numpy()[0, :, 0]
            pr = p * sc.sd[si] + sc.mu[si]
            y = wl[i0:i0 + L, si]
            m = gap & np.isfinite(y)
            if m.sum() < 24:
                continue
            rows.append(dict(站=STATIONS[sid][0], si=si, wi=wi, i0=i0,
                             MAE=np.abs(pr[m] - y[m]).mean(),
                             # 缺口内的"事件强度"：相对调和预测的偏离
                             surge=np.std((y - d["harm"][i0:i0 + L, si])[m])))

    df = pd.DataFrame(rows)
    df.to_csv(DATA_PROC / "p1_逐窗诊断.csv", index=False, encoding="utf-8-sig")
    q = df["MAE"].quantile([.05, .5, .95]).values
    print(f"864 个窗口的 MAE 分布：5% {q[0]*100:.2f} / 中位 {q[1]*100:.2f} / 95% {q[2]*100:.2f} cm"
          f"（最大值 {df['MAE'].max()*100:.1f} cm）")
    corr = np.corrcoef(df["MAE"], df["surge"])[0, 1]
    print(f"MAE 与缺口内增水强度的相关：{corr:.2f}")

    lo = df.nsmallest(3, "MAE").iloc[0]
    hi = df.nlargest(3, "MAE").iloc[0]
    print(f"最好窗口：{lo['站']} MAE={lo['MAE']*100:.2f} cm；最差窗口：{hi['站']} MAE={hi['MAE']*100:.2f} cm")
    make_fig(d, b, model, ck, dev, sc, lo, hi, df, corr)


def make_fig(d, b, model, ck, dev, sc, lo, hi, df, corr):
    import matplotlib.pyplot as plt
    setup()
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 6.2), gridspec_kw={"height_ratios": [1, 1]})

    for col, row in enumerate([lo, hi]):
        si, i0 = int(row["si"]), int(row["i0"])
        others = [s for s in range(len(d["sids"])) if s != si]
        masks = mask_for(CASE, "block", 72, 200, L, SEED + si)
        # 直接按窗口下标重建那张考卷
        masks = mask_for(CASE, "block", 72, len(window_starts(d["split"][2].stop - d["split"][2].start, L, STRIDE)), L, SEED + si)
        wi = int(row["wi"])
        gap = masks[wi]
        x = make_x(b, i0, i0 + L, si, others)
        if x.shape[1] != ck["n_ch"]:
            x = np.delete(x, 2, axis=1)
        xt = x.copy()
        xt[:, 0] = np.where(gap, 0.0, xt[:, 0]); xt[:, 1] = np.where(gap, 0.0, xt[:, 1])
        with torch.no_grad():
            p = model(torch.from_numpy(xt[None].astype("float32")).to(dev)).cpu().numpy()[0, :, 0]
        pr = p * sc.sd[si] + sc.mu[si]
        y = d["wl"][i0:i0 + L, si]
        t = np.arange(L)

        ax = axes[0, col]
        ax.axvspan(np.flatnonzero(gap)[0], np.flatnonzero(gap)[-1], color="#f4a261", alpha=.15)
        ax.plot(t, y, lw=2.0, c="#111", label="真值")
        ax.plot(t, np.where(gap, pr, np.nan), lw=1.4, c="#e63946", label="LSTM 补全")
        ax.plot(t, d["harm"][i0:i0 + L, si], lw=1.0, ls="--", c="#457b9d", label="调和外推")
        kind = "最好" if col == 0 else "最差"
        ax.set_title(f"{kind}窗口 · {row['站']} · MAE {row['MAE']*100:.2f} cm"
                     f"（缺口内增水标准差 {row['surge']*100:.1f} cm）", fontsize=10)
        ax.set_ylabel("水位 (m)"); ax.grid(alpha=.2)
        if col == 0:
            ax.legend(fontsize=8, loc="upper right")

        ax = axes[1, col]
        e = np.where(gap, pr - y, np.nan)
        ax.bar(t, e * 100, color=["#e63946" if abs(v) > 5 else "#8ecae6" for v in np.nan_to_num(e * 100)],
               width=1.0)
        ax.axhline(0, c="#333", lw=.8)
        ax.set_ylabel("误差 (cm)"); ax.set_xlabel("窗口内小时")
        ax.grid(alpha=.2)

    fig.suptitle("同一模型、同样 72 h 缺口：864 个窗口里最好与最差的两个"
                 f"（MAE 与增水强度相关 r={corr:.2f}）", fontsize=11)
    fig.tight_layout()
    p = FIG / "p1_最好最差窗口.png"; fig.savefig(p, dpi=170); plt.close(fig)
    print("已输出", p)


if __name__ == "__main__":
    main()