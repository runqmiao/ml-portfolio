#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""43_mix_dataset.py — 把 ε=0.1 与 ε=0.05 的路线 B 数据集交错合并成 50 断面集（混合 ε 训练用）。

交错顺序: e10_0, e05_0, e10_1, e05_1, ...  → 索引 i%5 的 5 折对两个 ε 的断面划分一致。
用法: python 43_mix_dataset.py
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def interleave(a, b):
    assert a.shape[0] == b.shape[0]
    out = np.empty((2 * a.shape[0],) + a.shape[1:], dtype=a.dtype)
    out[0::2] = a; out[1::2] = b
    return out


def main():
    a = np.load(os.path.join(RES, "b_dataset_e10.npz"))
    b = np.load(os.path.join(RES, "b_dataset_e05.npz"))
    NS = a["secs"].shape[0]
    secs = np.array([f"e10_{s}" for s in a["secs"]] + [f"e05_{s}" for s in b["secs"]])
    # 交错重排
    order = np.empty(2 * NS, dtype=int); order[0::2] = np.arange(NS); order[1::2] = NS + np.arange(NS)
    out = {}
    eps_a = np.full(NS, 0.1, dtype=float)          # e10 数据集建得早，没有 eps 字段
    eps_b = np.full(NS, 0.05, dtype=float) if "eps" not in b.files else np.full(NS, float(b["eps"]), dtype=float)
    out["eps"] = interleave(eps_a, eps_b)
    for k in a.files:
        if k in ("secs", "eps"): continue
        arr = np.concatenate([a[k], b[k]], axis=0)
        out[k] = arr[order]
    out["secs"] = secs[order]
    np.savez_compressed(os.path.join(RES, "b_dataset_mix.npz"), **out)
    print("saved b_dataset_mix.npz NS =", 2 * NS, "secs[:4] =", out["secs"][:4])


if __name__ == "__main__":
    main()
