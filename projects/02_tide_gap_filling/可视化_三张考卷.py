# -*- coding: utf-8 -*-
"""把 step2 造的三张考卷画出来：长缺口 / 短缺口 / 随机点。"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

BASE = Path(__file__).resolve().parent
D = BASE / "数据"

fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=False)

for ax, (名, 标题, 色), 缩放 in zip(
    axes,
    [("长缺口", "考卷 A：8 段长缺口（30–91 天，共 12,696 h）", "#e8a33d"),
     ("短缺口", "考卷 B：40 段短缺口（6–144 h，共 3,072 h）", "#4c8fd0"),
     ("随机点", "考卷 C：5% 随机点缺失（MCAR）", "#8b6bb1")],
    [None, None, 720],
):
    z = np.load(D / f"缺损_{名}.npz")
    t = z["time"].astype("datetime64[h]")
    x = z["x_true"]
    m = z["mask"]

    if 缩放 is None:
        ax.plot(t, x, lw=0.4, color="#4a4a4a", zorder=2)
        ax.fill_between(t, 0, 5, where=~m, color=色, alpha=0.55, lw=0, zorder=1)
    else:  # 只放大一段，否则 5% 散点在全尺度上糊成一条带
        sl = slice(20000, 20000 + 缩放)
        ax.plot(t[sl], x[sl], lw=0.8, color="#4a4a4a", zorder=2)
        ax.scatter(t[sl][~m[sl]], x[sl][~m[sl]], s=12, color=色, zorder=3, label="被挖掉")
        ax.legend(loc="upper right", fontsize=9)

    ax.set_title(标题, fontsize=13)
    ax.set_ylabel("水位 (m)")
    ax.set_ylim(0, 4.6)
    ax.grid(alpha=0.25, lw=0.5)

axes[-1].set_xlabel("时间（考卷 C 为局部放大 720 h）")
for lab in axes[-1].get_xticklabels():
    lab.set_rotation(20)
    lab.set_ha("right")
fig.suptitle("三张考卷：缺口位置、长度与密度（Lview 站，2003–2009）", fontsize=15)
fig.tight_layout()
out = BASE / "考卷示意图_三张.png"
fig.savefig(out, dpi=150)
print("saved", out)
