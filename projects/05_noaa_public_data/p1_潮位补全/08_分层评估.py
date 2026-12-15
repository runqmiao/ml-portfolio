# -*- coding: utf-8 -*-
"""P1 第 8 步：分层评估 —— 模型到底在什么情况下赢。

平均指标会把两件相反的事混在一起：
  * 平常天：潮汐占 90%，插值一条正弦几乎就是标准答案，任何模型都赢不了；
  * 增水天：非潮汐部分（气压、风、暖涡）主导，插值开始失真，这时才考验"学到了物理没有"。
所以按窗口内的增水强度分层再比一次。这不是为了挑一个好看的数，而是为了说清适用边界：
在什么条件下该用模型，什么条件下用三条线的插值就够了。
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
from src.config import DATA_PROC, SEED, STATIONS
from src.models import TideLSTM, pick_device
from src.tide_pipe import L, attach_harmonic, build_arrays, load_all, make_x

STRIDE = L // 2


def main():
    d = load_all()
    d = attach_harmonic(d)
    b = build_arrays(d)
    sids, wl, obs, harm = d["sids"], d["wl"], d["obs"], d["harm"]
    tr, va, te = d["split"]
    starts = window_starts(te.stop - te.start, L, STRIDE)
    mu = np.nanmean(np.where(obs[tr], wl[tr], np.nan), axis=0)
    sd = np.nanstd(np.where(obs[tr], wl[tr], np.nan), axis=0)
    dev = pick_device()

    ck = torch.load(DATA_PROC / "p1_lstm_noharm.pt", map_location=dev, weights_only=False)
    model = TideLSTM(ck["n_ch"], hidden=ck["hidden"], layers=ck["layers"], bidir=True)
    model.load_state_dict(ck["sd"]); model.to(dev).eval()

    rows = []
    for si, sid in enumerate(sids):
        names = [s for s in range(len(sids)) if s != si]
        for cname, seg in [("连续 24h", 24), ("连续 72h", 72)]:
            masks = mask_for(cname, "block", seg, len(starts), L, SEED + si)
            xs, truths, preds, sur = [], [], [], []
            for wi, s0 in enumerate(starts):
                i0 = te.start + s0
                x = make_x(b, i0, i0 + L, si, names)
                if x.shape[1] != ck["n_ch"]:
                    x = np.delete(x, 2, axis=1)
                gap = masks[wi]
                x[:, 0] = np.where(gap, 0.0, x[:, 0])
                x[:, 1] = np.where(gap, 0.0, x[:, 1])
                xs.append(x)
                y = wl[i0:i0 + L, si].astype("float64")
                h = harm[i0:i0 + L, si].astype("float64")
                # 基线：调和 + 残差线性插值（只用未遮挡点）
                m = np.isfinite(y) & ~gap
                r = np.where(m, y - h, np.nan)
                rf = np.interp(np.arange(L), np.flatnonzero(np.isfinite(r)), r[np.isfinite(r)]) \
                    if np.isfinite(r).sum() > 1 else np.zeros(L)
                preds.append(h + rf)
                truths.append(y)
                # 增水强度：窗口内 观测残差 的标准差（用真值算，只用于分层，不参与预测）
                sur.append(np.nanstd(np.where(m, y - h, np.nan)))

            X = torch.from_numpy(np.stack(xs).astype("float32")).to(dev)
            with torch.no_grad():
                pz = np.concatenate([model(X[k:k + 32]).cpu().numpy()[..., 0]
                                     for k in range(0, len(X), 32)])
            ml = pz * sd[si] + mu[si]
            truths, preds, sur = np.array(truths), np.array(preds), np.array(sur)

            thr = np.nanpercentile(sur, 80)
            for tag, sel in [("平静（残差小 80%）", sur <= thr), ("增水活跃（前 20%）", sur > thr)]:
                Y, Pb, Pm, M = [], [], [], []
                for wi in np.flatnonzero(sel):
                    Y.append(truths[wi]); Pb.append(preds[wi]); Pm.append(ml[wi])
                    M.append(masks[wi] & np.isfinite(truths[wi]))
                if not Y:
                    continue
                Y, Pb, Pm, M = map(np.array, (Y, Pb, Pm, M))
                eb = np.abs(Y - Pb)[M]; em = np.abs(Y - Pm)[M]
                rows.append({"考卷": cname, "分层": tag, "站": STATIONS[sid][0],
                             "窗口数": int(sel.sum()),
                             "调和+插值 MAE(cm)": eb.mean() * 100,
                             "LSTM MAE(cm)": em.mean() * 100,
                             "改善(%)": (1 - em.mean() / max(eb.mean(), 1e-9)) * 100})

    df = pd.DataFrame(rows)
    df.to_csv(DATA_PROC / "p1_分层评估.csv", index=False)
    g = df.groupby(["考卷", "分层"]).agg({"窗口数": "sum",
                                        "调和+插值 MAE(cm)": "mean",
                                        "LSTM MAE(cm)": "mean",
                                        "改善(%)": "mean"}).round(2)
    print(g.to_string())
    print("\n已保存", DATA_PROC / "p1_分层评估.csv")


if __name__ == "__main__":
    main()