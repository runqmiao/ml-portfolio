# -*- coding: utf-8 -*-
"""P1 第 18 步：表格模型对照组作图（读 p1_GBDT基线.csv + p1_模型成绩.csv）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import DATA_PROC, FIG
from src.plotting import setup

setup()
import matplotlib.pyplot as plt
CASES_USE = ["随机 5%", "连续 24h", "连续 72h", "连续 168h"]

gb = pd.read_csv(DATA_PROC / "p1_GBDT基线.csv").set_index("考卷")
ms = pd.read_csv(DATA_PROC / "p1_模型成绩.csv")
lstm = (ms.groupby(["考卷", "方法"])["MAE"].mean().unstack() * 100)["noharm"]

interp = gb.loc[CASES_USE, "残差插值_MAE_cm"].values
gbt = gb.loc[CASES_USE, "GBDT_MAE_cm"].values
lst = lstm.loc[CASES_USE].values

x = np.arange(len(CASES_USE))
w = 0.26
fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.35, 1]})

ax = axes[0]
b1 = ax.bar(x - w, interp, w, label="缺口两端线性插值（同输入）", color="#9aa5b1")
b2 = ax.bar(x, gbt, w, label="GBDT（AutoGluon 同族）", color="#2f6f9f")
b3 = ax.bar(x + w, lst, w, label="LSTM（noharm，同输入不含调和）", color="#c0504d")
for bs in (b1, b2, b3):
    ax.bar_label(bs, fmt="%.2f", fontsize=8.5, padding=1.5)
ax.set_xticks(x); ax.set_xticklabels(CASES_USE)
ax.set_ylabel("MAE (cm)")
ax.set_ylim(0, max(interp.max(), lst.max()) * 1.28)
ax.set_title("① 散点缺测：表格模型略优；连续缺口：序列模型明显更优")
ax.legend(fontsize=9, loc="upper left")
ax.grid(axis="y", alpha=.25)

ax = axes[1]
rel = (gbt - lst) / lst * 100
cols = ["#2f6f9f" if v < 0 else "#c0504d" for v in rel]
ax.barh(x, rel, color=cols)
for i, v in enumerate(rel):
    ax.text(v + (1.5 if v > 0 else -1.5), i, f"{v:+.0f}%",
            va="center", ha="left" if v > 0 else "right", fontsize=10)
ax.set_yticks(x); ax.set_yticklabels(CASES_USE)
ax.axvline(0, color="k", lw=.8)
ax.set_xlabel("GBDT 相对 LSTM 的误差变化（负=更好）")
ax.set_title("② 连续缺口上 GBDT 比 LSTM 差 34–52%")
ax.set_xlim(min(rel) * 1.35, max(rel) * 1.35)
ax.grid(axis="x", alpha=.25)
ax.invert_yaxis()

fig.suptitle("P1 表格模型对照组：两条腿走路，而不是二选一", fontsize=13, y=.99)
fig.tight_layout()
out = FIG / "p1_GBDT对照.png"
fig.savefig(out, dpi=160, bbox_inches="tight")
print("已保存", out)
print(pd.DataFrame({"考卷": CASES_USE, "插值": interp, "GBDT": gbt, "LSTM": lst,
                    "GBDT相对LSTM%": rel.round(1)}).to_string(index=False))