# -*- coding: utf-8 -*-
"""123_compare_wloss.py —— 逐格点等权损失 vs 体积加权损失的 A/B 对比。

读 results/band_metrics.json（旧口径权重）与 results/band_metrics_wloss.json（新口径权重），
四个面板：逐断面总误差、分频段误差、物理成分拆分、以及"加权后还剩多少优势"。
"""
import json, os
import numpy as np
from matplotlib import rcParams
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
rcParams["axes.unicode_minus"] = False

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(PROJ, "results")
A = json.load(open(os.path.join(R, "band_metrics.json")))          # 旧：等权损失
B = json.load(open(os.path.join(R, "band_metrics_wloss.json")))    # 新：体积加权损失
cases = [k for k in A if k != "_mean" and k in B]
print("%-24s %8s %8s %8s | %8s %8s" % ("断面", "旧-加权", "新-加权", "变化", "旧", "新"))
for c in cases:
    a, b = A[c], B[c]
    print("%-24s %7.1f%% %7.1f%% %+7.1f | %7.1f%% %7.1f%%" % (
        c.replace("schism_2dv_", ""), 100 * a["w_relL2"], 100 * b["w_relL2"],
        100 * (b["w_relL2"] - a["w_relL2"]), 100 * a["relL2"], 100 * b["relL2"]))
am, bm = A["_mean"], B["_mean"]
for k in ["w_relL2", "w_relL2_base", "w_relL2_mean", "w_relL2_anom", "relL2", "relL2_anom"]:
    print("%-22s 旧 %.1f%%  新 %.1f%%" % (k, 100 * am[k], 100 * bm[k]))

fig, axes = plt.subplots(2, 2, figsize=(13.5, 9))
fig.suptitle("体积加权损失 A/B：同一数据、同一模型结构，只改 loss 的范数", fontsize=12)

ax = axes[0, 0]
x = np.arange(len(cases)); wd = 0.38
ax.bar(x - wd / 2, [100 * A[c]["w_relL2"] for c in cases], wd, color="0.65", label="旧：等权 loss")
ax.bar(x + wd / 2, [100 * B[c]["w_relL2"] for c in cases], wd, color="tab:blue", label="新：体积加权 loss")
for i, c in enumerate(cases):
    ax.text(i + wd / 2, 100 * B[c]["w_relL2"] + 0.4,
            "%+.1f" % (100 * (B[c]["w_relL2"] - A[c]["w_relL2"])),
            ha="center", fontsize=7, color="tab:blue")
ax.set_xticks(x); ax.set_xticklabels([c.replace("schism_2dv_", "") for c in cases], fontsize=8, rotation=20)
ax.set_ylabel("体积加权相对 L2 / %"); ax.set_title("(a) 逐断面：验收口径=体积加权（越低越好）", fontsize=10)
ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.25, axis="y")

ax = axes[0, 1]
comps = [("总场", "w_relL2", "w_relL2_base"), ("时均", "w_relL2_mean", "w_relL2_mean_base"),
         ("扰动", "w_relL2_anom", "w_relL2_anom_base")]
xx = np.arange(len(comps)); wd = 0.26
ax.bar(xx - wd, [100 * am[c[1]] for c in comps], wd, color="0.65", label="旧 loss")
ax.bar(xx, [100 * bm[c[1]] for c in comps], wd, color="tab:blue", label="新 loss")
ax.bar(xx + wd, [100 * bm[c[2]] for c in comps], wd, color="0.75", hatch="//", edgecolor="w", label="基线")
for i, c in enumerate(comps):
    ax.text(i - wd, 100 * am[c[1]] + 0.3, "%.1f" % (100 * am[c[1]]), ha="center", fontsize=7.5)
    ax.text(i, 100 * bm[c[1]] + 0.3, "%.1f" % (100 * bm[c[1]]), ha="center", fontsize=7.5, color="tab:blue")
ax.set_xticks(xx); ax.set_xticklabels([c[0] for c in comps], fontsize=9)
ax.set_ylabel("体积加权相对 L2 / %"); ax.set_title("(b) 物理成分拆分（7 断面均值）", fontsize=10)
ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.25, axis="y")

ax = axes[1, 0]
bands = ["LOW", "M2", "M4", "HIGH"]
xx = np.arange(len(bands)); wd = 0.38
ax.bar(xx - wd / 2, [100 * am[b + "_relL2"] for b in bands], wd, color="0.65", label="旧 loss")
ax.bar(xx + wd / 2, [100 * bm[b + "_relL2"] for b in bands], wd, color="tab:blue", label="新 loss")
for i, b in enumerate(bands):
    d = 100 * (bm[b + "_relL2"] - am[b + "_relL2"])
    ax.text(i + wd / 2, 100 * bm[b + "_relL2"] + 0.5, "%+.1f" % d, ha="center", fontsize=7.5, color="tab:blue")
ax.set_xticks(xx); ax.set_xticklabels(["LOW\n0.25–0.7 fM2", "M2\n0.7–1.3", "M4\n1.7–2.3", "HIGH\n>2.5"], fontsize=8)
ax.set_ylabel("带内相对 L2 / %"); ax.set_title("(c) 分频段（未加权带内口径）", fontsize=10)
ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.25, axis="y")

ax = axes[1, 1]
labels = ["总场", "时均", "扰动"]
old = np.array([100 * am["w_relL2"], 100 * am["w_relL2_mean"], 100 * am["w_relL2_anom"]])
new = np.array([100 * bm["w_relL2"], 100 * bm["w_relL2_mean"], 100 * bm["w_relL2_anom"]])
base = np.array([100 * am["w_relL2_base"], 100 * am["w_relL2_mean_base"], 100 * am["w_relL2_anom_base"]])
for i, lb in enumerate(labels):
    ax.plot([0, 1], [old[i], new[i]], "o-", color="tab:blue", lw=2, ms=6)
    ax.text(-0.06, old[i], "%.1f" % old[i], ha="right", fontsize=8.5, color="0.35")
    ax.text(1.06, new[i], "%.1f" % new[i], ha="left", fontsize=8.5, color="tab:blue")
    ax.text(0.5, (old[i] + new[i]) / 2 + 0.4, lb, ha="center", fontsize=9)
    ax.axhline(base[i], color="0.85", lw=1, ls=":")
ax.set_xlim(-0.3, 1.3); ax.set_xticks([0, 1]); ax.set_xticklabels(["旧：等权 loss", "新：体积加权 loss"], fontsize=9)
ax.set_ylabel("体积加权相对 L2 / %"); ax.set_title("(d) 优势还剩多少（虚线=双线性基线）", fontsize=10)
ax.grid(alpha=0.25, axis="y")

fig.tight_layout(rect=[0, 0, 1, 0.95])
out = os.path.join(R, "wloss_ab.png")
fig.savefig(out, dpi=180, bbox_inches="tight"); fig.savefig(out.replace(".png", ".pdf"), bbox_inches="tight")
print("已保存", out)
