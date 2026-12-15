#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""69_plot_openbc_compare.py —— 三档算例的驻波/行波对比

对比 schism_2dv_truth_sponge2（强海绵）、schism_2dv_openbc（双开+eta=0）、
schism_2dv_openbc2（双开+行波）
面板：
  a) 中层 M2 相位沿 x（unwrap）
  b) 中层 M2 振幅包络（节点）
  c) 指标条形：相位跨度、节点数、TJ 近底 M4/M2、相位锁 cos
"""
from __future__ import annotations
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib
plt.rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PHY = os.path.join(HERE, "synthetic", "physics")
RES = os.path.join(HERE, "results")
CASES = [("sponge2", "schism_2dv_truth_sponge2"), ("openbc", "schism_2dv_openbc"),
         ("openbc2", "schism_2dv_openbc2")]
COL = {"sponge2": "#7a7a7a", "openbc": "#3b7dd8", "openbc2": "#d1495b"}

out = {}
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.0))
for tag, case in CASES:
    f = os.path.join(PHY, "harmonics_%s.npz" % case)
    if not os.path.exists(f):
        print("缺 %s，跳过" % f); continue
    d = np.load(f)
    x, a2, p2 = d["x_km"], d["amp_u2"], d["pha_u2"]
    seg = (x > 20) & (x < 230)
    A = a2[seg, 20]
    good = A > A.max() * 0.5                    # 只用高振幅点，避开节点处相位噪声
    xg = x[seg][good]
    ph = np.degrees(np.unwrap(np.deg2rad(p2[seg, 20][good])))
    coef = np.polyfit(xg, np.deg2rad(ph), 1)
    span = np.degrees(coef[0] * 200.0)          # 相位斜率 × 200 km
    amp = a2[seg, 20]; med = np.median(amp)
    lows = np.sum(np.diff((amp < 0.3 * med).astype(int)) == 1)
    out[tag] = {"span_deg": float(span), "nodes": int(lows), "amp_med": float(med),
                "amp_max": float(amp.max())}
    ax[0].plot(xg, ph, "o", ms=3, color=COL[tag], alpha=.55)
    ax[0].plot(xg, np.degrees(np.polyval(coef, xg)), color=COL[tag], lw=1.8,
               label="%s (%.0f°)" % (tag, span))
    ax[1].plot(x[seg], amp / amp.max(), color=COL[tag], lw=1.4, label=tag)

ax[0].set_xlabel("x (km)"); ax[0].set_ylabel("M2 相位（deg，高振幅点）")
ax[0].set_title("中层 M2 相位沿程：驻波 vs 行波"); ax[0].legend(fontsize=9)
ax[1].set_xlabel("x (km)"); ax[1].set_ylabel("中层 |U_M2| / 断面最大")
ax[1].set_title("中层振幅包络（节点即驻波特征）"); ax[1].legend(fontsize=9)

tags = [t for t, _ in CASES if t in out]
vals = [out[t]["span_deg"] for t in tags]
ax[2].bar(range(len(tags)), vals, color=[COL[t] for t in tags])
ax[2].set_xticks(range(len(tags))); ax[2].set_xticklabels(tags, fontsize=9)
ax[2].axhline(360, ls="--", c="k", lw=1); ax[2].text(0.0, 370, "一个波长", fontsize=8)
ax[2].set_ylabel("相位斜率 × 200 km（deg）"); ax[2].set_title("传播性指标：>360° 才算行波")

for a in ax: a.grid(alpha=.3)
plt.tight_layout()
png = os.path.join(RES, "openbc_compare.png")
plt.savefig(png, dpi=160)
json.dump(out, open(os.path.join(RES, "openbc_compare.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
print("saved", png)
