# -*- coding: utf-8 -*-
"""P1 第 21 步：空间场到底有没有被用上（消融）

3.17 的线性筛选说：加 NCEP 空间场能把亚潮余水位的可解释度从 0.208 抬到 0.335。
但 04 训练出的 `noharm_sp` 在四张考卷上和 `noharm` 打平（差 ±1%）。
两种可能必须分开：
  (a) 模型根本没在用这批通道（白加了，工程白费）；
  (b) 模型在用，但这批信息对"逐时缺口"没有增量（筛选口径与任务口径不一致）。

做法同 16 号脚本：只改推理时的输入，不重训。
  正常 / 空间通道置零 / 空间通道在时间上平移 5 天
读法：置零后明显变差 → 在用；置零后不变 → 没用上。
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
from src.config import DATA_PROC, SEED
from src.models import TideLSTM, pick_device
from src.tide_pipe import L, attach_harmonic, attach_spatial, build_arrays, load_all, make_x

STRIDE = L // 2
CASES_USE = ("随机 5%", "连续 24h", "连续 72h", "连续 168h")
N_SP = 6


def infer(model, bundle, te, si, starts, masks, dev, sp_mode="normal"):
    S = bundle["z"].shape[1]
    others = [s for s in range(S) if s != si]
    xs = []
    for wi, s0 in enumerate(starts):
        i0 = te.start + s0
        x = make_x(bundle, i0, i0 + L, si, others, use_harm=False, use_sp=True)
        gap = masks[wi]
        x[:, 0] = np.where(gap, 0.0, x[:, 0])
        x[:, 1] = np.where(gap, 0.0, x[:, 1])
        if sp_mode == "zero":
            x[:, -10:-4] = 0.0
        elif sp_mode == "shift":
            x[:, -10:-4] = np.roll(x[:, -10:-4], 24 * 5, axis=0)
        xs.append(x)
    X = torch.from_numpy(np.stack(xs).astype("float32")).to(dev)
    outs = []
    with torch.no_grad():
        for k in range(0, len(X), 32):
            outs.append(model(X[k:k + 32]).cpu().numpy()[..., 0])
    return np.concatenate(outs)


def main():
    d = attach_harmonic(load_all())
    d = attach_spatial(d)
    tr, va, te = d["split"]
    wl, obs = d["wl"], d["obs"]
    mu = np.nanmean(np.where(obs[tr], wl[tr], np.nan), axis=0)
    sd = np.nanstd(np.where(obs[tr], wl[tr], np.nan), axis=0)
    sd[sd < 1e-6] = 1.0
    bundle = build_arrays(d)
    dev = pick_device()

    ck = torch.load(DATA_PROC / "p1_lstm_noharm_sp.pt", map_location=dev, weights_only=False)
    model = TideLSTM(ck["n_ch"], hidden=128, layers=2, bidir=True).to(dev)
    model.load_state_dict(ck["sd"]); model.eval()
    print(f"载入 noharm_sp：{ck['n_ch']} 通道（末尾 6 个是空间场，-10:-4）")

    starts = window_starts(te.stop - te.start, L, STRIDE)
    rows = []
    for case in [c for c in CASES if c[0] in CASES_USE]:
        for mode in ("normal", "zero", "shift"):
            Y, P = [], []
            for si in range(len(d["sids"])):
                masks = mask_for(case[0], case[1], case[2], len(starts), L, SEED + si)
                pz = infer(model, bundle, te, si, starts, masks, dev, mode)
                for wi, s0 in enumerate(starts):
                    gap = masks[wi]
                    y = wl[te.start + s0:te.start + s0 + L, si]
                    hit = gap & (obs[te.start + s0:te.start + s0 + L, si] > 0.5) & np.isfinite(y)
                    if hit.sum() == 0:
                        continue
                    Y.append(y[hit]); P.append(pz[wi][hit] * sd[si] + mu[si])
            y = np.concatenate(Y); p = np.concatenate(P)
            rows.append({"考卷": case[0], "输入": mode, "MAE_cm": np.abs(p - y).mean() * 100})
        sub = [r for r in rows if r["考卷"] == case[0]]
        base = sub[0]["MAE_cm"]
        print(f"  {case[0]:8s} 正常 {base:5.2f} | 置零 {sub[1]['MAE_cm']:5.2f} " +
              f"({(sub[1]['MAE_cm']/base-1)*100:+.1f}%) | 平移5天 {sub[2]['MAE_cm']:5.2f} " +
              f"({(sub[2]['MAE_cm']/base-1)*100:+.1f}%)", flush=True)

    df = pd.DataFrame(rows).round(3)
    df.to_csv(DATA_PROC / "p1_空间场消融.csv", index=False, encoding="utf-8-sig")
    piv = df.pivot(index="考卷", columns="输入", values="MAE_cm").reindex([c[0] for c in CASES if c[0] in CASES_USE])
    print("\n空间通道消融（MAE, cm）")
    print(piv.round(2).to_string())


if __name__ == "__main__":
    main()