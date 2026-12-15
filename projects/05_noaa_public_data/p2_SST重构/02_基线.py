# -*- coding: utf-8 -*-
"""P2 第 2 步：先跑插值基线（最近邻 / Laplace 调和填充）。

为什么要专门的调和填充：海温场在没有源汇的短距离内近似满足 Laplace 方程，
"四邻域平均"迭代出来的解，就是双线性插值的极限形式。
神经网络的 RMSE 如果打不过它，说明学到的东西不值钱。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import DATA_PROC, SEED
from src.metrics import grad_error, masked_rmse
from src.sst_pipe import laplace_fill, load, nearest_fill, sample_mask, split_and_norm

CASES = [("方块 10%", "patch", 0.10), ("方块 20%", "patch", 0.20),
         ("方块 30%", "patch", 0.30), ("条带 15%", "stripe", 0.15)]


def test_masks(n, h, w, case, seed=SEED):
    kind, frac = case[1], case[2]
    rng = np.random.default_rng(seed)
    return [sample_mask(kind, h, w, frac, rng) for _ in range(n)]


def main():
    d = split_and_norm(load())
    z, ocean, te = d["z"], d["ocean"], d["split"][2]
    h, w = ocean.shape
    idx = np.arange(te.start, te.stop)
    print(f"测试日数 {len(idx)}，格点 {h}×{w}，海洋 {int(ocean.sum())}")

    rows = []
    for case in CASES:
        masks = test_masks(len(idx), h, w, case)
        for name, fn in [("最近邻", lambda f, m: nearest_fill(f, m, ocean)),
                         ("Laplace填充", lambda f, m: laplace_fill(f, m, ocean))]:
            rm, ge, me = [], [], []
            for k, i in enumerate(idx):
                f = z[i].copy()
                m = masks[k] & ocean
                if m.sum() < 10:
                    continue
                p = fn(f, m)
                rm.append(masked_rmse(f, p, m))
                ge.append(grad_error(f, p, m))
                me.append(np.mean(np.abs((f - p)[m])) * d["sd"])
            rows.append({"考卷": case[0], "方法": name,
                         "RMSE": np.mean(rm) * d["sd"], "MAE": np.mean(me),
                         "梯度误差": np.mean(ge) * d["sd"]})
            print(f"  {case[0]:8s} {name:10s} RMSE={np.mean(rm)*d['sd']:.3f}°C  "
                  f"MAE={np.mean(me):.3f}°C")

    pd.DataFrame(rows).to_csv(DATA_PROC / "p2_基线成绩.csv", index=False)
    print("已保存", DATA_PROC / "p2_基线成绩.csv")


if __name__ == "__main__":
    main()