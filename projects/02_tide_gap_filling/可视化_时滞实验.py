# -*- coding: utf-8 -*-
"""时滞对齐实验的结果图：配对种子 + 逐段拆解。"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

BASE = Path(__file__).resolve().parent
d = json.load(open(BASE / "数据" / "实验_时滞对齐结果.json", encoding="utf-8"))
行 = d["明细"]

方案 = ["①原样", "②解析对齐", "③仅因果"]
种子 = [9, 10, 11]
表 = {r["方案"] + str(r["种子"]): r for r in 行}

fig, (左, 右) = plt.subplots(1, 2, figsize=(13.5, 5.6), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1.35]})

# ---- 左：配对种子 ----
色 = ["#2f6fa8", "#c0504d", "#7f7f7f"]
x = np.arange(len(方案))
for i, s in enumerate(种子):
    y = [表[f"{m}{s}"]["rmse"] for m in 方案]
    左.plot(x, y, "o-", color=色[i], lw=1.6, ms=7, alpha=0.85, label=f"种子 {s}")
for j, m in enumerate(方案):
    v = [表[f"{m}{s}"]["rmse"] for s in 种子]
    左.hlines(np.mean(v), j - 0.28, j + 0.28, color="k", lw=2.6)
    左.text(j, np.mean(v) + 0.006, f"{np.mean(v):.3f}", ha="center",
            fontsize=10, fontweight="bold")
左.set_xticks(x)
左.set_xticklabels(["①原样\n(钟表对齐)", "②解析对齐\n(双向平移)", "③仅因果\n(只延后 Astoria)"],
                   fontsize=10)
左.set_ylabel("长缺口 RMSE (m)")
左.set_title("A  同一批种子下的配对比较：横线 = 3 种子均值", fontsize=11)
左.legend(fontsize=9, loc="upper left")
左.grid(alpha=0.25, lw=0.5)
左.set_ylim(0.455, 0.60)
左.text(0.98, 0.03, "三条线斜率不同：种子11 几乎持平，种子9 明显变差",
        transform=左.transAxes, ha="right", fontsize=9, color="#555")

# ---- 右：逐段 ----
段号 = np.arange(1, 9)
长 = [1080, 720, 1440, 2184, 1824, 1824, 1440, 2184]
a = [np.mean([表[f"①原样{s}"]["逐段RMSE"][i] for s in 种子]) for i in range(8)]
b = [np.mean([表[f"②解析对齐{s}"]["逐段RMSE"][i] for s in 种子]) for i in range(8)]
宽 = 0.36
右.bar(段号 - 宽 / 2, a, 宽, color="#2f6fa8", label="①原样")
右.bar(段号 + 宽 / 2, b, 宽, color="#c0504d", label="②解析对齐")
for i in range(8):
    dlt = b[i] - a[i]
    右.text(段号[i], max(a[i], b[i]) + 0.03, f"{dlt:+.2f}",
            ha="center", fontsize=9,
            color="#c0504d" if dlt > 0 else "#2f6fa8")
右.set_xticks(段号)
右.set_xticklabels([f"段{i}\n{l // 24}天" for i, l in zip(段号, 长)], fontsize=8.5)
右.set_ylabel("逐段 RMSE (m)")
右.set_title("B  拆到每一段：5/8 段对齐更好，唯独段4（洪水）被拖崩", fontsize=11)
右.legend(fontsize=9)
右.grid(alpha=0.25, lw=0.5, axis="y")
右.annotate("2006-01 洪水段\n+0.14 m，一段拖垮整体", xy=(4.18, 1.01), xytext=(5.4, 1.10),
            fontsize=9, color="#c0504d",
            arrowprops=dict(arrowstyle="->", color="#c0504d", lw=1.2))
右.set_ylim(0, 1.18)

out = BASE / "实验_时滞对齐结果.png"
fig.savefig(out, dpi=150)
print("saved", out)
