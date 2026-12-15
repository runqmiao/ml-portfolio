# -*- coding: utf-8 -*-
"""P1 第 22 步：空间场的信息，是不是已经被"邻站水位"代理了？

21 号消融给出的信号是矛盾的：
  · 空间通道置零只差 1–2%，说明它**不是必需**；
  · 但时间平移 5 天差 3–4%，说明模型**确实在用它的对时信息**。
唯一的解释是"信息冗余但被依赖"——网络能靠别的通道学到等价的东西。

可证伪的推论：如果冗余来源是**7 个邻站水位**（它们本身就是大尺度风场的"结果变量"），
那么把邻站拿掉、只留本站，空间场就应该开始有用。

四组对照（同 40 epoch / 同 seed / 同考卷）：
  single       单站，无空间场
  single_sp    单站 + 6 个 NCEP 空间通道
  noharm       8 站，无空间场
  noharm_sp    8 站 + 6 个 NCEP 空间通道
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
# (mode, 用邻站?, 用调和?, 用空间场?)
# (mode, 用邻站?, 用调和?, 用空间场?)  —— 两组各自只差"有没有空间场"
MODELS = [("single_nh", False, False, False), ("single_sp", False, False, True),
          ("noharm", True, False, False), ("noharm_sp", True, False, True)]


def infer(model, ck, bundle, te, si, starts, masks, dev, use_harm, use_sp):
    S = bundle["z"].shape[1]
    others = [] if ck["mode"].startswith("single") else [s for s in range(S) if s != si]
    xs = []
    for wi, s0 in enumerate(starts):
        i0 = te.start + s0
        x = make_x(bundle, i0, i0 + L, si, others, use_harm=use_harm, use_sp=use_sp)
        assert x.shape[1] == ck["n_ch"], f"{ck['mode']} 通道 {x.shape[1]} != {ck['n_ch']}"
        gap = masks[wi]
        x[:, 0] = np.where(gap, 0.0, x[:, 0])
        x[:, 1] = np.where(gap, 0.0, x[:, 1])
        xs.append(x)
    X = torch.from_numpy(np.stack(xs).astype("float32")).to(dev)
    outs = []
    with torch.no_grad():
        for k in range(0, len(X), 32):
            y = model(X[k:k + 32])
            if use_harm:
                y = y + X[k:k + 32, :, 2:3]  # 训练时网络只学残差，推理必须加回调和
            outs.append(y.cpu().numpy()[..., 0])
    return np.concatenate(outs)


def main():
    d = attach_harmonic(load_all())     # single 组要用调和通道，必须先挂上
    d = attach_spatial(d)
    tr, va, te = d["split"]
    wl, obs = d["wl"], d["obs"]
    mu = np.nanmean(np.where(obs[tr], wl[tr], np.nan), axis=0)
    sd = np.nanstd(np.where(obs[tr], wl[tr], np.nan), axis=0)
    sd[sd < 1e-6] = 1.0
    bundle = build_arrays(d)
    dev = pick_device()

    models = {}
    for mode, use_nb, use_harm, use_sp in MODELS:
        f = DATA_PROC / f"p1_lstm_{mode}.pt"
        if not f.exists():
            print("缺检查点", f.name); continue
        ck = torch.load(f, map_location=dev, weights_only=False)
        m = TideLSTM(ck["n_ch"], hidden=128, layers=2, bidir=True).to(dev)
        m.load_state_dict(ck["sd"]); m.eval()
        models[mode] = (m, ck, use_harm, use_sp)
        print(f"  {mode:10s} {ck['n_ch']} 通道")

    starts = window_starts(te.stop - te.start, L, STRIDE)
    rows = []
    for case in [c for c in CASES if c[0] in CASES_USE]:
        for mode, (m, ck, use_harm, use_sp) in models.items():
            Y, P = [], []
            for si in range(len(d["sids"])):
                masks = mask_for(case[0], case[1], case[2], len(starts), L, SEED + si)
                pz = infer(m, ck, bundle, te, si, starts, masks, dev, use_harm, use_sp)
                for wi, s0 in enumerate(starts):
                    gap = masks[wi]
                    y = wl[te.start + s0:te.start + s0 + L, si]
                    hit = gap & (obs[te.start + s0:te.start + s0 + L, si] > 0.5) & np.isfinite(y)
                    if hit.sum() == 0:
                        continue
                    Y.append(y[hit]); P.append(pz[wi][hit] * sd[si] + mu[si])
            y = np.concatenate(Y); p = np.concatenate(P)
            rows.append({"考卷": case[0], "方法": mode, "MAE_cm": np.abs(p - y).mean() * 100})
        sub = {r["方法"]: r["MAE_cm"] for r in rows if r["考卷"] == case[0]}
        print(f"  {case[0]:8s} " + " | ".join(f"{k} {v:5.2f}" for k, v in sub.items()), flush=True)

    df = pd.DataFrame(rows).round(3)
    df.to_csv(DATA_PROC / "p1_空间场_单站对照.csv", index=False, encoding="utf-8-sig")
    piv = df.pivot(index="考卷", columns="方法", values="MAE_cm").reindex([c[0] for c in CASES if c[0] in CASES_USE])
    piv["单站增益%"] = (piv["single_sp"] / piv["single_nh"] - 1) * 100
    piv["多站增益%"] = (piv["noharm_sp"] / piv["noharm"] - 1) * 100
    print("\n【空间场在单站与多站下的增益】MAE (cm)")
    print(piv.round(2).to_string())


if __name__ == "__main__":
    main()