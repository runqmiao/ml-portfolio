# -*- coding: utf-8 -*-
"""P1 第 3 步：先把基线跑出来，把"及格线"钉死。

顺序很重要：**先基线，后模型**。
反过来做，人会不自觉地挑一个刚好被自己模型打败的基线（比如只跟自己比）。

一条实操教训（这一版就是踩出来的）：
调和分析如果**只在 240h 窗口内拟合**，遇到 168h 连续缺口时观测点只剩 72 个，
而 41 个分潮要 83 个未知数 —— 方程欠定，解会炸（RMSE 直接到 2.6 m）。
所以调和常数必须用**长历史标定**：这里用缺口前 365 天的观测拟合，再外推进窗口。
这不是"给基线开小灶"，而是任何一个做潮汐的人都会这么做。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import baselines as B
from src.cases import CASES, mask_for, window_starts
from src.config import DATA_PROC, SEED
from src.metrics import all_metrics
from src.tide_pipe import L, load_all

STRIDE = L // 2
CTX = 180 * 24          # 调和常数标定窗：缺口前半年（够分辨 K1/P1 这类相邻分潮）


def harmonic_pred(wl, obs, te, starts, si, masks):
    """为每个测试窗口算调和预测。

    ★ 关键：拟合时必须把**人工挖掉的缺口**排除掉。
      第一版没排除，等于让基线在标定调和常数时"看过答案"，
      随机缺口的 MAE 会被压到 1 cm 以内，模型永远打不过 —— 那是假的。
      真实场景里你不知道缺口里的值，基线也不能知道。
    """
    out = []
    for wi, s0 in enumerate(starts):
        i0 = te.start + s0
        c0 = max(0, i0 - CTX)
        sl = slice(c0, i0 + L)
        y = wl[sl, si]
        m = obs[sl, si] & np.isfinite(y)
        # 扣掉窗口内被人工遮挡的位置（它们在 c0..i0+L 里的相对位置是 L 段末尾）
        m[-L:][masks[wi]] = False
        t = np.arange(c0, i0 + L, dtype="float64")
        h = B.harmonic(t, y, m)
        out.append(h[-L:])
    return np.stack(out)          # (n_win, L)


def main():
    d = load_all()
    sids, wl, obs = d["sids"], d["wl"], d["obs"]
    tr, va, te = d["split"]
    n_test = te.stop - te.start
    starts = window_starts(n_test, L, STRIDE)
    print(f"站数 {len(sids)}，测试段 {n_test} 小时，每站 {len(starts)} 个窗口")

    floor = 0.2 * np.nanstd(np.where(obs[tr], wl[tr], np.nan), axis=0)

    rows, keep_pred = [], {}
    for si, sid in enumerate(sids):
        for cname, kind, param in CASES:
            masks = mask_for(cname, kind, param, len(starts), L, SEED + si)
            hcache = harmonic_pred(wl, obs, te, starts, si, masks)
            for mname in ("前值填充", "线性插值", "调和+残差插值"):
                Y, P, M = [], [], []
                for wi, s0 in enumerate(starts):
                    i0 = te.start + s0
                    y = wl[i0:i0 + L, si].astype("float64")
                    m = np.isfinite(y) & (masks[wi] == False)
                    hit = masks[wi]
                    if hit.sum() == 0 or m.sum() < 24:
                        continue
                    if mname == "前值填充":
                        p = B.locf(y, m)
                    elif mname == "线性插值":
                        p = B.linear(y, m)
                    else:
                        h = hcache[wi]
                        r = np.where(m, y - h, np.nan)
                        if np.isfinite(r).sum() > 1:
                            r_fill = np.interp(np.arange(L), np.flatnonzero(np.isfinite(r)),
                                               r[np.isfinite(r)])
                        else:
                            r_fill = np.zeros(L)
                        p = h + r_fill
                    Y.append(y); P.append(p); M.append(hit)
                    if si == 0 and cname == "连续 72h" and wi < 3:
                        keep_pred.setdefault(mname, []).append(p.copy())
                if not Y:
                    continue
                Y, P, M = np.array(Y), np.array(P), np.array(M)
                met = all_metrics(Y, P, M, floor[si])
                rows.append({"站": si, "考卷": cname, "方法": mname, **met})

    df = pd.DataFrame(rows)
    df.to_csv(DATA_PROC / "p1_基线成绩.csv", index=False)
    if keep_pred:
        np.savez(DATA_PROC / "p1_基线示例.npz", **{k: np.array(v) for k, v in keep_pred.items()})
    print("已保存", DATA_PROC / "p1_基线成绩.csv")

    piv = df.groupby(["考卷", "方法"])["MAE"].mean().unstack()[["前值填充", "线性插值", "调和+残差插值"]]
    piv = piv.reindex([c[0] for c in CASES])
    print("\n平均 MAE（m）")
    print(piv.round(4).to_string())


if __name__ == "__main__":
    main()