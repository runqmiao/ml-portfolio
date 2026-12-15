# -*- coding: utf-8 -*-
"""第 4 讲配图：滑窗长什么样 + 随机切分为什么必然作弊。"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from numpy.lib.stride_tricks import sliding_window_view

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

BASE = Path(__file__).resolve().parent
D = BASE / "数据"
L, H = 336, 1

z = np.load(D / "水位_主表.npz")
time, x = z["time"], z["Lview"].astype(float)
N = len(x)


def 滑窗(xx, L, H, 段起, 段止, stride=1):
    W = sliding_window_view(np.asarray(xx, dtype=float), L)
    起, 止 = max(L, 段起 + L), 段止 - H + 1
    下标 = np.arange(起, 止, stride)
    return np.ascontiguousarray(W[下标 - L]), np.stack([xx[i:i + H] for i in 下标]), 下标


b1 = int(np.searchsorted(time, np.datetime64("2007-01-01")))
b2 = int(np.searchsorted(time, np.datetime64("2008-01-01")))
mu, sd = x[:b1].mean(), x[:b1].std()
xz = (x - mu) / sd

fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.3, 1]})

# ---- 面板 A：滑窗几何 ----
s, 展示长 = 900, 760
seg = x[s:s + 展示长]
tt = np.arange(len(seg))
a1.plot(tt, seg, lw=0.9, color="#333333", zorder=3, label="Lview 水位")

窗口 = [(0, "#4c8fd0", "样本 1"), (250, "#e8a33d", "样本 2（右移 250 格）")]
for 起点, c, 名 in 窗口:
    a1.add_patch(plt.Rectangle((起点, 0.2), L, 4.05, color=c, alpha=0.13, lw=1.2, ec=c))
    a1.text(起点 + L / 2, 4.85, f"{名}：X = {L} h", ha="center", va="center",
            fontsize=9, color=c, fontweight="bold")
    a1.plot([起点 + L / 2, 起点 + L / 2], [4.65, 4.3], color=c, lw=1)
    目标 = 起点 + L
    a1.scatter([目标], [seg[目标]], s=42, color=c, zorder=6, edgecolor="white")
    a1.annotate("y（下一小时）", xy=(目标, seg[目标]), xytext=(目标 + 18, seg[目标] + 0.55),
                fontsize=8.5, color=c,
                arrowprops=dict(arrowstyle="->", color=c, lw=1.2))

a1.set_xlim(0, 展示长)
a1.set_ylim(0.2, 5.3)
a1.set_xlabel("小时")
a1.set_ylabel("水位 (m)")
a1.set_yticks([0.5, 1.5, 2.5, 3.5, 4.5])
a1.set_title(f"滑窗：L = {L} h（14 天 ≈ 27 个 M2 周期），stride = 1", fontsize=12)
a1.grid(alpha=0.25, lw=0.5)

# ---- 面板 B：最近距离对比 ----
_, _, idx_all = 滑窗(xz, L, H, 0, N, 1)
rng = np.random.default_rng(42)
洗 = rng.permutation(len(idx_all))
随测, 随训 = idx_all[洗[:len(idx_all) // 5]], idx_all[洗[len(idx_all) // 5:]]
_, _, iv = 滑窗(xz, L, H, b1, b2, 1)
_, _, it = 滑窗(xz, L, H, b2, N, 1)


def 最近距离(测, 训):
    训 = np.sort(训)
    pos = np.clip(np.searchsorted(训, 测), 1, len(训) - 1)
    return np.minimum(np.abs(测 - 训[pos - 1]), np.abs(测 - 训[pos]))


d_r = 最近距离(随测, 随训)
d_t = 最近距离(it, np.arange(0, b1))

名 = ["随机 80/20 切分", "按时间切分"]
中位 = [np.median(d_r), np.median(d_t)]
比例 = [(d_r <= L).mean() * 100, (d_t <= L).mean() * 100]
色 = ["#d9534f", "#3c9d6e"]

ypos = [1, 0]
for yy, v, n, c_, r in zip(ypos, 中位, 名, 色, 比例):
    a2.plot([1, v], [yy, yy], color=c_, lw=1.2, ls=":", alpha=0.9)
    a2.scatter([v], [yy], s=110, color=c_, zorder=5, edgecolor="white", lw=1.2)
    a2.text(max(v * 2.2, 3), yy, f"中位 {v:,.0f} h", va="center", fontsize=10, color=c_, fontweight="bold")
    a2.text(1.3, yy - 0.30, f"≤336 h 的比例：{r:.0f}%", va="center", fontsize=9, color="#555")

a2.set_xscale("log")
a2.set_xlim(1, 2e6)
a2.set_ylim(-0.7, 1.5)
a2.set_yticks(ypos)
a2.set_yticklabels(名, fontsize=10)
a2.set_xlabel("测试样本到最近训练样本的距离（h，对数轴）")
a2.set_title("泄漏有多大：随机切 vs 按时间切", fontsize=12)
a2.grid(alpha=0.25, lw=0.5, axis="x")
a2.axvline(336, ls="--", lw=1, color="#888")
a2.text(336 * 1.15, 1.30, "336 h = L", fontsize=8.5, color="#666")

fig.suptitle("第 4 讲：窗口怎么切，以及为什么不能随机切", fontsize=15)
fig.tight_layout(rect=[0, 0, 1, 0.93])
out = BASE / "滑窗与泄漏示意图.png"
fig.savefig(out, dpi=150)
print("saved", out, "| 中位距离:", 中位, "| ≤L 比例:", 比例)
