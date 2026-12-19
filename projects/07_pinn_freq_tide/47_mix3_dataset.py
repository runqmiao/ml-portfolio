#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""47_mix3_dataset.py — 把 ε=0.1 / 0.05 / 0.02 三个路线 B 数据集交错合并成 75 断面集（3ε 混合训练用）。

交错顺序: e10_0, e05_0, e02_0, e10_1, e05_1, e02_1, ...  → 索引 i%5 的 5 折对每个 ε 都是 5 断面的划分。
用法: python 47_mix3_dataset.py
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def main():
    a = np.load(os.path.join(RES, "b_dataset_e10.npz"))
    b = np.load(os.path.join(RES, "b_dataset_e05.npz"))
    c = np.load(os.path.join(RES, "b_dataset_e02.npz"))
    NS = a["secs"].shape[0]
    assert b["secs"].shape[0] == NS and c["secs"].shape[0] == NS
    epsvals = [0.1, 0.05, 0.02]
    secs = np.array([f"e10_{s}" for s in a["secs"]] + [f"e05_{s}" for s in b["secs"]] + [f"e02_{s}" for s in c["secs"]])
    order = np.empty(3 * NS, dtype=int)
    order[0::3] = np.arange(NS); order[1::3] = NS + np.arange(NS); order[2::3] = 2 * NS + np.arange(NS)
    out = {}
    eps_a = np.full(NS, epsvals[0]); eps_b = np.full(NS, epsvals[1]); eps_c = np.full(NS, epsvals[2])
    out["eps"] = np.concatenate([eps_a, eps_b, eps_c])[order]
    for k in a.files:
        if k in ("secs", "eps"):
            continue
        arr = np.concatenate([a[k], b[k], c[k]], axis=0)
        out[k] = arr[order]
    out["secs"] = secs[order]
    np.savez_compressed(os.path.join(RES, "b_dataset_mix3.npz"), **out)
    print("saved b_dataset_mix3.npz NS =", 3 * NS, "secs[:6] =", out["secs"][:6], "eps[:6] =", out["eps"][:6])


if __name__ == "__main__":
    main()