# -*- coding: utf-8 -*-
"""115_plot_gen11.py —— 11 条未见断面 × 5 档的跨断面泛化图表（7 条旧 + 4 条新）。

数据来源（两段，口径差异必须写进图注）：
  旧 7 条：results/gen8_table.json（loo/all 用 10 算例池）
  新 4 条：results/metrics_zs14.json / metrics_loo14_<idx>.json / metrics_fte14_<idx>.json / metrics_all14.json
           （loo/all 用 14 算例池）

可比性：
  base / zs / ft 三档严格可比（zs 训练集恒为 R06 族 0,1,2；ft 从同一 model_zs_t.pt 出发只喂 51 帧）
  loo / all 两档：新 4 条的训练池 13/14 条，旧 7 条是 9/10 条 → 新行天然占便宜，不能逐行硬比

输出：results/gen11_table.json、results/generalization11.png/.pdf
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
R = os.path.join(PROJ, "results")

IDX = {"r03": 10, "r07": 11, "l8": 12, "l9": 13}
CASE = lambda s: "schism_2dv_" + s

old = json.load(open(os.path.join(R, "gen8_table.json")))


def load(name):
    p = os.path.join(R, name)
    if not os.path.exists(p):
        return None
    return json.load(open(p))


def one(m, s):
    pc = m["per_case"]
    return pc[CASE(s)]["relL2"] * 100.0, pc[CASE(s)]["relL2_base"] * 100.0


zs = load("metrics_zs14.json")
allm = load("metrics_all14.json")

rows = {}
for s in old:
    rows[s] = dict(old[s])
    rows[s]["src"] = "gen8"
for s, i in IDX.items():
    if zs is None:
        continue
    z, b = one(zs, s)
    d = {"zs": z, "base": b, "src": "gen14"}
    lo = load("metrics_loo14_%d.json" % i)
    ft = load("metrics_fte14_%d.json" % i)
    am = load("metrics_all14.json")
    d["loo"] = one(lo, s)[0] if lo else float("nan")
    d["ft"] = one(ft, s)[0] if ft else float("nan")
    d["all"] = one(am, s)[0] if am else float("nan")
    rows[s] = d

order = ["nw8", "r05", "jmnw3", "r02", "r01", "r08", "l13", "r03", "r07", "l8", "l9"]
tag = {"nw8": "199 km 无陆架", "r05": "372 km 浅深端", "jmnw3": "436 km 同类型",
       "r02": "1003 km 最长", "r01": "944 km 全深海", "r08": "335 km 最浅陆架",
       "l13": "521 km 落差最大", "r03": "678 km 中等", "r07": "409 km 浅陆架",
       "l8": "315 km 全深水", "l9": "334 km 中等"}
keys = [("base", "双线性基线", "#9aa5b1"),
        ("zs", "零样本（仅 R06 族）", "#5b8ff9"),
        ("loo", "留一（排除该条）", "#5ad8a6"),
        ("ft", "微调 51 帧", "#f6bd16"),
        ("all", "同分布（全池联合）", "#e8684a")]

json.dump(rows, open(os.path.join(R, "gen11_table.json"), "w"), indent=1, ensure_ascii=False)
print("%-6s %7s %7s %7s %7s %7s" % ("断面", "双线性", "零样本", "留一", "微调51", "同分布"))
for s in order:
    d = rows.get(s)
    if not d:
        continue
    print("%-6s %7.2f %7.2f %7.2f %7.2f %7.2f" % (s, d["base"], d["zs"], d["loo"], d["ft"], d["all"]))
for k in ["base", "zs", "loo", "ft", "all"]:
    v = [rows[s][k] for s in order if s in rows]
    print("均值 %-6s %.2f  倍数 %.2f×" % (k, np.mean(v), np.mean([rows[s]["base"] for s in order if s in rows]) / np.mean(v)))

fig, ax = plt.subplots(figsize=(13.0, 4.8))
n = len(order)
w = 0.155
x = np.arange(n)
for k, (key, lab, col) in enumerate(keys):
    v = [rows[s][key] if s in rows else 0 for s in order]
    ax.bar(x + (k - 2) * w, v, w, label=lab, color=col, edgecolor="k", lw=0.4)
    for xi, vi in zip(x + (k - 2) * w, v):
        if vi == vi:
            ax.text(xi, vi + 0.3, "%.1f" % vi, ha="center", va="bottom", fontsize=6.0, rotation=90)
ax.axvline(6.5, color="k", ls="--", lw=0.9, alpha=0.5)
ax.text(6.5, ax.get_ylim()[1] * 0.97, " 新增 4 条（留一/同分布训练池 13/14 条）", fontsize=7.5, va="top", ha="left", color="0.3")
ax.set_xticks(x)
ax.set_xticklabels(["%s\n%s" % (s, tag[s]) for s in order], fontsize=7.6)
ax.set_ylabel("相对 L2 / % （越低越好）")
ax.set_ylim(0, 33)
ax.grid(axis="y", alpha=0.25)
ax.legend(fontsize=8, ncol=5, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.14))
ax.set_title("跨断面泛化：11 条未见过断面 × 5 档（embargo 0.5 d，身份通道=潮族）", fontsize=11, pad=30)
fig.tight_layout()
fig.savefig(os.path.join(R, "generalization11.png"), dpi=160, bbox_inches="tight")
fig.savefig(os.path.join(R, "generalization11.pdf"), bbox_inches="tight")
print("已写 results/generalization11.png")
