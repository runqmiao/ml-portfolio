# -*- coding: utf-8 -*-
"""P1.5（时均条件化）与 P3（列式共享权重）的 A/B：四面板。

对照臂：
  base    UNet 基线（results/static_ctrl → band_metrics_sta_ctl.json）
  meanctx UNet + 粗场时均通道（band_metrics_mc.json）
  col64   列式共享权重，width=64（band_metrics_col.json）
  col192  列式共享权重，width=192（band_metrics_col192.json）
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["PingFang HK", "Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

R = "results"
ARMS = [("base", "_sta_ctl", "UNet 基线", "#7f8c8d", 267.6),
        ("mc", "_mc", "UNet+时均通道", "#c0392b", 268.2),
        ("col64", "_col", "列式 width=64", "#2c6fbb", 36.1),
        ("col192", "_col192", "列式 width=192", "#16a085", 302.0)]
BANDS = ["LOW", "M2", "M4", "HIGH"]
BLAB = {"LOW": "低频", "M2": "M2", "M4": "M4", "HIGH": "高频"}

D = {}
for k, suf, lab, col, par in ARMS:
    p = os.path.join(R, "band_metrics%s.json" % suf)
    if os.path.exists(p):
        D[k] = json.load(open(p))

keys = [k for k in D if k in ("base", "mc", "col64", "col192")]
cases = [c for c in D["base"] if c != "_mean"]
short = lambda c: c.replace("schism_2dv_", "")

fig, ax = plt.subplots(2, 2, figsize=(13.5, 10))

# (a) 逐断面总误差
w = 0.8 / len(keys)
for i, k in enumerate(keys):
    vals = [100 * D[k][c]["w_relL2"] if c in D[k] else np.nan for c in cases]
    ax[0, 0].bar(np.arange(len(cases)) + (i - (len(keys) - 1) / 2) * w, vals, w,
                 label=[a[2] for a in ARMS if a[0] == k][0], color=[a[3] for a in ARMS if a[0] == k][0])
ax[0, 0].set_xticks(range(len(cases))); ax[0, 0].set_xticklabels([short(c) for c in cases])
ax[0, 0].set_ylabel("体积加权相对 L2 (%)")
ax[0, 0].set_title("（a）逐断面总误差：两个新臂都没压低基线", fontsize=11)
ax[0, 0].legend(fontsize=8.5); ax[0, 0].grid(alpha=.25, axis="y")

# (b) 成分增量
idx = np.arange(2)
for i, k in enumerate(keys):
    if k == "base":
        continue
    dm = np.mean([100 * (D[k][c]["w_relL2_mean"] - D["base"][c]["w_relL2_mean"]) for c in cases if c in D[k]])
    da = np.mean([100 * (D[k][c]["w_relL2_anom"] - D["base"][c]["w_relL2_anom"]) for c in cases if c in D[k]])
    ax[0, 1].bar(idx + (i - 1.5) * 0.2, [dm, da], 0.2,
                 label=[a[2] for a in ARMS if a[0] == k][0], color=[a[3] for a in ARMS if a[0] == k][0])
ax[0, 1].axhline(0, c="k", lw=1)
ax[0, 1].set_xticks(idx); ax[0, 1].set_xticklabels(["Δ 时均", "Δ 扰动"])
ax[0, 1].set_ylabel("相对基线的差（%，负值更好）")
ax[0, 1].set_title("（b）成分增量：时均全变差，扰动小幅变好", fontsize=11)
ax[0, 1].legend(fontsize=8.5); ax[0, 1].grid(alpha=.25, axis="y")

# (c) 分频段
for i, k in enumerate(keys):
    vals = [np.mean([100 * D[k][c]["bands"][b]["relL2"] for c in cases if c in D[k]]) for b in BANDS]
    ax[1, 0].bar(np.arange(4) + (i - (len(keys) - 1) / 2) * w, vals, w,
                 label=[a[2] for a in ARMS if a[0] == k][0], color=[a[3] for a in ARMS if a[0] == k][0])
ax[1, 0].set_xticks(range(4)); ax[1, 0].set_xticklabels([BLAB[b] for b in BANDS])
ax[1, 0].set_ylabel("带内相对误差 (%)")
ax[1, 0].set_title("（c）分频段（三断面均值）", fontsize=11)
ax[1, 0].legend(fontsize=8.5); ax[1, 0].grid(alpha=.25, axis="y")

# (d) 参数效率
for k, suf, lab, col, par in ARMS:
    if k not in D:
        continue
    y = np.mean([100 * D[k][c]["w_relL2"] for c in cases if c in D[k]])
    ax[1, 1].scatter(par, y, s=110, c=col, edgecolor="w", zorder=3, label=lab)
    off = {"col64": (8, 10), "col192": (-30, -22), "mc": (-78, 12), "base": (10, -12)}.get(k, (6, 4))
    ax[1, 1].annotate("%s %.1f%%" % (lab, y), (par, y), fontsize=8, xytext=off, textcoords="offset points")
bil = np.mean([100 * D["base"][c]["w_relL2_base"] for c in cases])
ax[1, 1].axhline(bil, ls="--", c="gray", lw=1.2, label="双线性基线 %.1f%%" % bil)
ax[1, 1].set_xscale("log"); ax[1, 1].set_xlim(22, 900); ax[1, 1].set_ylim(12.2, 18.2)
ax[1, 1].set_xlabel("参数量（k，对数轴）"); ax[1, 1].set_ylabel("三断面均值总误差 (%)")
ax[1, 1].set_title("（d）参数效率：把参数砍到 1/7 就掉到双线性附近", fontsize=11)
ax[1, 1].legend(fontsize=8.5); ax[1, 1].grid(alpha=.25)

fig.suptitle("P1.5 与 P3 筛选：两条结构路线都没赢过基线 UNet", fontsize=13.5)
fig.tight_layout(rect=[0, 0, 1, .96])
fig.savefig(os.path.join(R, "p15_p3_ab.png"), dpi=170, bbox_inches="tight")
fig.savefig(os.path.join(R, "p15_p3_ab.pdf"), bbox_inches="tight")
print("已保存 results/p15_p3_ab.png / .pdf")
for k in keys:
    print("%-7s 总 %.2f%%  时均 %.2f%%  扰动 %.2f%%" % (
        k, 100 * np.mean([D[k][c]["w_relL2"] for c in cases if c in D[k]]),
        100 * np.mean([D[k][c]["w_relL2_mean"] for c in cases if c in D[k]]),
        100 * np.mean([D[k][c]["w_relL2_anom"] for c in cases if c in D[k]])))
