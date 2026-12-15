# -*- coding: utf-8 -*-
"""125_compare_tctx.py —— 逐帧独立 vs 带过去 2 帧时间上下文的 A/B。

关注点不是总 relL2，而是 11.4 第 3 条说的"高频能量补回来了、相位没修好"：
M4 / 高频的带内相关（cc）与误差是否真的动了。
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
A = json.load(open(os.path.join(R, "band_metrics.json")))       # 逐帧独立
B = json.load(open(os.path.join(R, "band_metrics_tctx.json")))  # 时间上下文
cases = [k for k in A if k != "_mean" and k in B]
am, bm = A["_mean"], B["_mean"]


def g(d, band, key):
    return d["bands"][band][key] if "bands" in d else d["%s_%s" % (band, key)]

print("%-8s %10s %10s | %10s %10s | %10s %10s" % ("断面", "w旧", "w新", "M4cc旧", "M4cc新", "HIcc旧", "HIcc新"))
for c in cases:
    a, b = A[c], B[c]
    print("%-8s %9.1f%% %9.1f%% | %10.3f %10.3f | %10.3f %10.3f" % (
        c.replace("schism_2dv_", ""), 100 * a["w_relL2"], 100 * b["w_relL2"],
        g(a, "M4", "cc"), g(b, "M4", "cc"), g(a, "HIGH", "cc"), g(b, "HIGH", "cc")))
print()
for k in ["w_relL2", "relL2", "LOW_relL2", "M2_relL2", "M4_relL2", "HIGH_relL2",
          "M4_cc", "HIGH_cc", "M2_cc", "w_relL2_mean", "w_relL2_anom"]:
    print("%-14s 旧 %.2f   新 %.2f" % (k, 100 * am[k] if "cc" not in k else am[k],
                                       100 * bm[k] if "cc" not in k else bm[k]))

fig, axes = plt.subplots(2, 2, figsize=(13.5, 9))
fig.suptitle("时间上下文 A/B：输入多给过去 2 帧粗场（其余完全同口径）", fontsize=12)

ax = axes[0, 0]
bands = ["LOW", "M2", "M4", "HIGH"]
x = np.arange(4); wd = 0.38
ax.bar(x - wd / 2, [100 * am[b + "_relL2"] for b in bands], wd, color="0.65", label="逐帧独立")
ax.bar(x + wd / 2, [100 * bm[b + "_relL2"] for b in bands], wd, color="tab:purple", label="+过去 2 帧")
for i, b in enumerate(bands):
    d = 100 * (bm[b + "_relL2"] - am[b + "_relL2"])
    ax.text(i + wd / 2, 100 * bm[b + "_relL2"] + 0.5, "%+.1f" % d, ha="center", fontsize=8, color="tab:purple")
ax.set_xticks(x); ax.set_xticklabels(["LOW", "M2", "M4", "高频"], fontsize=9)
ax.set_ylabel("带内相对 L2 / %"); ax.set_title("(a) 分频段误差", fontsize=10)
ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.25, axis="y")

ax = axes[0, 1]
ax.bar(x - wd / 2, [am[b + "_cc"] for b in bands], wd, color="0.65", label="逐帧独立")
ax.bar(x + wd / 2, [bm[b + "_cc"] for b in bands], wd, color="tab:purple", label="+过去 2 帧")
for i, b in enumerate(bands):
    d = bm[b + "_cc"] - am[b + "_cc"]
    ax.text(i + wd / 2, bm[b + "_cc"] + 0.002, "%+.3f" % d, ha="center", fontsize=8, color="tab:purple")
ax.set_ylim(0.85, 1.0)
ax.set_xticks(x); ax.set_xticklabels(["LOW", "M2", "M4", "高频"], fontsize=9)
ax.set_ylabel("带内相关系数"); ax.set_title("(b) 带内相关：相位对不对，看这里", fontsize=10)
ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.25, axis="y")

ax = axes[1, 0]
x2 = np.arange(len(cases)); wd2 = 0.38
ax.bar(x2 - wd2 / 2, [100 * A[c]["w_relL2"] for c in cases], wd2, color="0.65", label="逐帧独立")
ax.bar(x2 + wd2 / 2, [100 * B[c]["w_relL2"] for c in cases], wd2, color="tab:purple", label="+过去 2 帧")
for i, c in enumerate(cases):
    ax.text(i + wd2 / 2, 100 * B[c]["w_relL2"] + 0.4,
            "%+.1f" % (100 * (B[c]["w_relL2"] - A[c]["w_relL2"])), ha="center", fontsize=7, color="tab:purple")
ax.set_xticks(x2); ax.set_xticklabels([c.replace("schism_2dv_", "") for c in cases], fontsize=8, rotation=20)
ax.set_ylabel("体积加权相对 L2 / %"); ax.set_title("(c) 逐断面（体积加权）", fontsize=10)
ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.25, axis="y")

ax = axes[1, 1]
lab = ["总场", "时均", "扰动"]
old = [100 * am[k] for k in ["w_relL2", "w_relL2_mean", "w_relL2_anom"]]
new = [100 * bm[k] for k in ["w_relL2", "w_relL2_mean", "w_relL2_anom"]]
base = [100 * am[k] for k in ["w_relL2_base", "w_relL2_mean_base", "w_relL2_anom_base"]]
for i in range(3):
    ax.plot([0, 1], [old[i], new[i]], "o-", color="tab:purple", lw=2, ms=6)
    ax.text(-0.06, old[i], "%.1f" % old[i], ha="right", fontsize=8.5, color="0.35")
    ax.text(1.06, new[i], "%.1f" % new[i], ha="left", fontsize=8.5, color="tab:purple")
    ax.text(0.5, (old[i] + new[i]) / 2 + 0.4, lab[i], ha="center", fontsize=9)
    ax.axhline(base[i], color="0.85", lw=1, ls=":")
ax.set_xlim(-0.3, 1.3); ax.set_xticks([0, 1]); ax.set_xticklabels(["逐帧独立", "+过去 2 帧"], fontsize=9)
ax.set_ylabel("体积加权相对 L2 / %"); ax.set_title("(d) 物理成分（虚线=双线性基线）", fontsize=10)
ax.grid(alpha=0.25, axis="y")

fig.tight_layout(rect=[0, 0, 1, 0.95])
out = os.path.join(R, "tctx_ab.png")
fig.savefig(out, dpi=180, bbox_inches="tight"); fig.savefig(out.replace(".png", ".pdf"), bbox_inches="tight")
print("已保存", out)
