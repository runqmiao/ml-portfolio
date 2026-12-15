#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
07_plot_masspump.py —— 诊断"开边界质量泵动"：Cd=0.02 + ifltype=0 的 1 天验证跑
读 schism_2dv/outputs/schout_000000_*.nc，出四联图：
  ① 表层/底层最大 |u| 时序（摩阻加倍无效）
  ② 开边界单宽输运（单调增长 → 净入流，不是振荡）
  ③ 全域平均水位（-0.88 → +1.31 m 漂移）
  ④ TJ-A1 垂向 |u| 剖面在 1/6/12/24 h 的形态
运行环境：~/anaconda3/envs/ML/bin/python
"""
import os
import re
import glob
import numpy as np
import netCDF4 as nc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

CASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "schism_2dv")
OUT = os.path.join(CASE, "outputs")

files = sorted(glob.glob(os.path.join(OUT, "schout_000000_*.nc")),
               key=lambda p: int(re.search(r"_(\d+)\.nc$", p).group(1)))

frames = []
for f in files:
    ds = nc.Dataset(f)
    if ds.dimensions["time"].size == 0:
        ds.close(); continue
    t = float(ds.variables["time"][0]) / 3600.0
    e = ds.variables["elev"][0].filled(np.nan)
    h = ds.variables["hvel"][0].filled(np.nan)
    z = ds.variables["zcor"][0].filled(np.nan)
    ds.close()
    frames.append(dict(t=t, e=e, h=h, z=z))

t = np.array([fr["t"] for fr in frames])
us_max = np.array([np.nanmax(np.hypot(fr["h"][..., 0], fr["h"][..., 1])[:, -1]) for fr in frames])
ub_max = np.array([np.nanmax(np.hypot(fr["h"][..., 0], fr["h"][..., 1])[:, 0]) for fr in frames])
e_mean = np.array([np.nanmean(fr["e"]) for fr in frames])
e_rng = np.array([np.nanmax(fr["e"]) - np.nanmin(fr["e"]) for fr in frames])

# 开边界节点（hgrid 最后两个节点 1001/1002，深水端）
NB = 1001
trans = []
for fr in frames:
    u = np.hypot(fr["h"][..., 0], fr["h"][..., 1])
    dz = np.abs(np.diff(fr["z"], axis=1))
    trans.append(float((u[:, 1:] * dz).sum(axis=1)[NB]))
trans = np.array(trans)

# TJ-A1 垂向剖面（节点 303）
NJ = 303
snap = {}
for target in (1.0, 6.0, 12.0, 24.0):
    k = int(np.argmin(np.abs(t - target)))
    snap[target] = frames[k]

fig, ax = plt.subplots(2, 2, figsize=(14, 10))

# ① 流速
a = ax[0, 0]
a.plot(t, us_max, "o-", color="#c0392b", lw=2, ms=4, label="表层最大 |u|")
a.plot(t, ub_max, "s-", color="#2c3e50", lw=2, ms=4, label="底层最大 |u|")
a.axhline(0.02, ls="--", color="#7f8c8d", lw=1.2, label="理论正压量级 η√(g/H)≈0.017 m/s")
a.set_xlabel("时间 (h)"); a.set_ylabel("|u| (m/s)")
a.set_title("① 摩阻 Cd 0.0025→0.02 无效：峰值仍 5.29 m/s", fontsize=13, loc="left")
a.legend(fontsize=10, loc="upper left"); a.grid(alpha=0.3)

# ② 边界单宽输运
a = ax[0, 1]
a.plot(t, trans, "o-", color="#8e44ad", lw=2.2, ms=4)
a.fill_between(t, 0, trans, color="#8e44ad", alpha=0.15)
a.set_xlabel("时间 (h)"); a.set_ylabel("单宽输运 ∫u dz (m²/s)")
a.set_title("② 开边界(节点 %d)输运单调增长 → 净入流" % NB, fontsize=13, loc="left")
a.grid(alpha=0.3)
a.annotate("24 h 已达 %.0f m²/s\n按 2677 m 水深折 ≈ %.1f m/s" % (trans[-1], trans[-1] / 2677),
           xy=(t[-1], trans[-1]), xytext=(t[-1] * 0.42, trans[-1] * 0.62),
           fontsize=11, arrowprops=dict(arrowstyle="->", color="#555"))

# ③ 平均水位
a = ax[1, 0]
a.plot(t, e_mean, "o-", color="#27ae60", lw=2, ms=4, label="全域平均水位")
a.plot(t, e_rng, "^-", color="#d35400", lw=1.6, ms=4, label="全域水位极差（最高−最低）")
a.axhline(0, color="k", lw=0.8)
a.set_xlabel("时间 (h)"); a.set_ylabel("水位 (m)")
a.set_title("③ 平均水位 −0.88→+1.31 m：腔内蓄水", fontsize=13, loc="left")
a.legend(fontsize=10); a.grid(alpha=0.3)

# ④ TJ-A1 垂向剖面
a = ax[1, 1]
for tt, c in zip((1.0, 6.0, 12.0, 24.0), ("#95a5a6", "#3498db", "#e67e22", "#e74c3c")):
    fr = snap[tt]
    u = np.hypot(fr["h"][..., 0], fr["h"][..., 1])[NJ]
    zz = fr["z"][NJ]
    a.plot(u, zz, "o-", ms=3, lw=1.6, color=c, label="t=%.0f h" % tt)
a.set_xlabel("|u| (m/s)"); a.set_ylabel("z (m，海底 −2003 → 海面 0)")
a.set_title("④ TJ-A1 垂向：流速全在近表层，底层恒 0", fontsize=13, loc="left")
a.legend(fontsize=10, loc="lower right"); a.grid(alpha=0.3)
a.axvline(0.02, ls="--", color="#7f8c8d", lw=1.2)

fig.suptitle("SCHISM 2DV 内潮算例 · ifltype=0 + Cd=0.02 一天验证诊断（2020-01-01 起 24 h）",
             fontsize=16, y=0.985)
fig.text(0.5, 0.945,
         "结论：5 m/s 不是底摩阻能压住的共振，而是开边界单向灌水导致的质量不守恒。\n"
         "Flather 辐射边界在本机 OLDIO 构建上三次尝试均失败。",
         ha="center", va="top", fontsize=11.5, color="#555")
fig.tight_layout(rect=[0, 0, 1, 0.895])
fig.savefig(os.path.join(CASE, "诊断_质量泵动.png"), dpi=170, facecolor="white")

# ---- 排版自检：算出每个标题的实际包围盒，检查是否相撞 ----
fig.canvas.draw()
r = fig.canvas.get_renderer()
inv = fig.transFigure.inverted()
def box(art):
    b = art.get_window_extent(renderer=r).transformed(inv)
    return round(b.x0, 3), round(b.y0, 3), round(b.x1, 3), round(b.y1, 3)
items = [("suptitle", fig._suptitle)] + [("ax%d" % i, a.title) for i, a in enumerate(ax.flat)] + \
        [("note", t) for t in fig.texts]
bo = {k: box(v) for k, v in items if v is not None}
for k, v in bo.items():
    print("box %-9s y0=%.3f y1=%.3f x0=%.3f x1=%.3f" % (k, v[1], v[3], v[0], v[2]))
note = bo.get("note"); axs = [v for k, v in bo.items() if k.startswith("ax")]
print("note 底 %.3f，最上方面板标题顶 %.3f，间距 %.3f（>0 即不重叠）"
      % (note[1], max(v[3] for v in axs), note[1] - max(v[3] for v in axs)))
print("suptitle 底 %.3f，note 顶 %.3f，间距 %.3f"
      % (bo["suptitle"][1], note[3], bo["suptitle"][1] - note[3]))
print("已输出:", os.path.join(CASE, "诊断_质量泵动.png"))
print("表层|u| 峰 %.3f m/s @ %.1f h；边界输运 24h %.0f m²/s；平均水位 %.2f→%.2f m"
      % (us_max.max(), t[us_max.argmax()], trans[-1], e_mean[0], e_mean[-1]))
