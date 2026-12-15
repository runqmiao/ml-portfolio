# -*- coding: utf-8 -*-
"""P1 第 20 步：NCEP 空间场筛选作图（读 p1_NCEP空间筛选.csv）。"""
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

df = pd.read_csv(DATA_PROC / "p1_NCEP空间筛选.csv")
avg = df[df["站"] == "平均"].iloc[0]
st = df[df["站"] != "平均"].reset_index(drop=True)

fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0), gridspec_kw={"width_ratios": [1.5, 1]})

ax = axes[0]
x = np.arange(len(st))
ax.bar(x - .2, st["R2_本地"], .4, label="本地（站上气压 + 风）", color="#8ecae6")
ax.bar(x + .2, st["R2_本地+空间"], .4, label="本地 + NCEP 空间场", color="#023047")
for i, v in enumerate(st["R2_本地+空间"]):
    ax.text(i + .2, v + .012, f"{v:.2f}", ha="center", fontsize=8)
ax.axhline(.40, ls="--", c="#c0504d", lw=1.4)
ax.text(len(st) - .4, .415, "判据 0.40", color="#c0504d", fontsize=9, ha="right")
ax.set_xticks(x); ax.set_xticklabels(st["站"], rotation=25, fontsize=8.5)
ax.set_ylabel("测试段 R²（亚潮余水位）"); ax.set_ylim(0, .58)
ax.grid(axis="y", alpha=.22); ax.legend(fontsize=9, loc="upper right")
ax.set_title("① 夏威夷三站过线（0.42–0.48），关岛两站加什么都不动", fontsize=10.5)

ax = axes[1]
names = ["本地", "+风环域", "+气压环域", "+梯度旋度", "三类全加"]
vals = [avg["R2_本地"], avg["+风环域"], avg["+气压环域"], avg["+梯度旋度"], avg["R2_本地+空间"]]
cols = ["#b0b7bf", "#7fa8c9", "#5b8db8", "#3a6f9c", "#023047"]
bars = ax.barh(np.arange(len(vals)), vals, color=cols)
for i, v in enumerate(vals):
    ax.text(v + .008, i, f"{v:.3f}", va="center", fontsize=9)
ax.set_yticks(np.arange(len(vals))); ax.set_yticklabels(names, fontsize=9)
ax.invert_yaxis()
ax.axvline(.40, ls="--", c="#c0504d", lw=1.4)
ax.axvline(.208, ls=":", c="#666", lw=1.0)
ax.set_xlim(0, .48); ax.set_xlabel("8 站平均测试段 R²")
ax.grid(axis="x", alpha=.22)
ax.set_title("② 三类互补，合计 +0.127（相对 +61%）", fontsize=10.5)

fig.suptitle("P1 第 19 步：空间气象场能补一部分，但补不到「够用」", fontsize=13, y=.99)
fig.tight_layout()
out = FIG / "p1_NCEP空间筛选.png"
fig.savefig(out, dpi=165, bbox_inches="tight")
print("已保存", out)
print(st[["站", "R2_本地", "R2_本地+空间", "增量"]].to_string(index=False))