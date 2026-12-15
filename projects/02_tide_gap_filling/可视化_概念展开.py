# -*- coding: utf-8 -*-
"""概念展开配图：最小二乘 / 异相相消 / R² 为负。"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

BASE = Path(__file__).resolve().parent
D = BASE / "数据"

# ================= 图 1：最小二乘在最小化什么 =================
z = np.load(D / "水位_主表.npz")
x = z["Lview"].astype(float)
t = np.arange(72)
段 = x[3000:3072]
小时 = t.astype(float)
X = np.column_stack([np.ones_like(小时),
                     np.cos(2*np.pi*小时/12.4206012),
                     np.sin(2*np.pi*小时/12.4206012)])
β, *_ = np.linalg.lstsq(X, 段, rcond=None)
拟合 = X @ β
残差 = 段 - 拟合
sse = (残差**2).sum()

fig, ax = plt.subplots(figsize=(10.5, 5.2))
ax.plot(小时, 段, "o", ms=3.5, color="#333", label="观测（72 小时）", zorder=3)
ax.plot(小时, 拟合, lw=2, color="#d9534f", label="M2 单分潮最小二乘拟合", zorder=4)
for i in range(0, 72, 2):
    ax.plot([小时[i], 小时[i]], [段[i], 拟合[i]], color="#888", lw=0.8, alpha=0.75, zorder=2)
ax.set_xlabel("小时")
ax.set_ylabel("水位 (m)")
ax.set_title(f"最小二乘在最小化「竖直残差平方和」：Σe² = {sse:.3f} m²", fontsize=13)
ax.legend(loc="upper right", fontsize=9)
ax.grid(alpha=0.25, lw=0.5)
fig.text(0.5, 0.015, "换个角度：解 β 等价于把观测向量投影到设计矩阵的列空间，残差与每一列正交 —— 这就是「最小」的几何含义",
         ha="center", fontsize=9, color="#444")
fig.tight_layout(rect=[0, 0.05, 1, 1])
fig.savefig(BASE / "概念_最小二乘.png", dpi=150)

# ================= 图 2：异相相消 =================
T = 12.4206012
tt = np.linspace(0, 26, 1200)
图, (a1, a2) = plt.subplots(2, 1, figsize=(10.5, 7.4), gridspec_kw={"height_ratios": [2.2, 1]})
# 同一 doy 的相邻年份：绝对时间差约 365 天，M2 相位 = 365*0.8412 h mod 12.4206 ≈ 8.9 h ≈ 258°
相位步 = (365 * 0.8412 % T) / T * 2 * np.pi
波 = []
for k in range(7):
    相位 = k * 相位步
    w = np.cos(2*np.pi*tt/T - 相位)
    波.append(w)
    a1.plot(tt, w + (6 - k)*2.2, lw=1.3, color=plt.cm.viridis(k/6))
    a1.text(26.3, (6 - k)*2.2, f"{2003+k}", fontsize=8.5, va="center", color=plt.cm.viridis(k/6))
平均 = np.mean(波, axis=0)
a1.set_xlim(0, 27.6)
a1.set_yticks([])
a1.set_xlabel("一天内的小时")
a1.set_title(f"同一 doy 的 7 个年份：M2 相位每年跳 {相位步*180/np.pi:.0f}°（≈ 反相），叠加后互相抵消", fontsize=12)
a1.grid(alpha=0.2, lw=0.5)

a2.plot(tt, 平均, lw=2.2, color="#d9534f", label="7 年平均（纯 M2）")
a2.axhline(0, color="#888", lw=0.8, ls="--")
a2.set_xlim(0, 26)
a2.set_ylim(-1.05, 1.05)
a2.set_xlabel("一天内的小时")
a2.set_ylabel("7 年平均")
a2.set_title(f"纯 M2 叠加后振幅只剩 {np.abs(平均).max():.3f}；真实数据里 M2 剩 17%（0.070/0.413），K1 剩 89%", fontsize=11.5)
a2.grid(alpha=0.2, lw=0.5)
a2.legend(loc="upper right", fontsize=9)
图.tight_layout()
图.savefig(BASE / "概念_异相相消.png", dpi=150)

# ================= 图 3：R² 为什么是负的 =================
zz = np.load(D / "缺损_长缺口.npz")
bp = np.load(D / "基线预测_长缺口.npz")
xt, mk = zz["x_true"], zz["mask"]
locf = bp["LOCF_前向填充"]
s, L = int(np.where(~mk)[0][0]), 1
# 找最长的一段（2184）
段s = []
i = 0
while i < len(mk):
    if not mk[i]:
        j = i
        while j < len(mk) and not mk[j]:
            j += 1
        段s.append((i, j - i)); i = j
    else:
        i += 1
s, L = max(段s, key=lambda v: v[1])
lo, hi = s - 240, s + L + 240
tt2 = np.arange(lo, hi)
tru = xt[lo:hi]
gap = np.zeros_like(tt2, dtype=bool)
gap[(tt2 >= s) & (tt2 < s + L)] = True
均值 = xt[s:s+L].mean()

e_locf = locf[s:s+L] - xt[s:s+L]
sse_locf = (e_locf**2).sum()
sstot = ((xt[s:s+L] - 均值)**2).sum()

fig, ax = plt.subplots(figsize=(12, 4.8))
ax.plot(tt2 - s, tru, lw=0.8, color="#333", label="真值")
ax.plot(tt2 - s, np.where(gap, locf[lo:hi], np.nan), lw=1.8, color="#4c8fd0", label="LOCF（水平线）")
ax.plot(tt2 - s, np.where(gap, 均值, np.nan), lw=1.8, color="#e8a33d", ls="--", label="缺口内均值")
ax.axvspan(0, L, color="#f3d9a4", alpha=0.25, lw=0)
ax.set_xlabel("距缺口起点（小时）")
ax.set_ylabel("水位 (m)")
ax.set_title(f"R² 为什么为负：LOCF 的 Σe² = {sse_locf:.0f}  >  「猜均值」的 SS_tot = {sstot:.0f}", fontsize=12)
ax.legend(loc="upper left", fontsize=9)
ax.grid(alpha=0.25, lw=0.5)
fig.tight_layout()
fig.savefig(BASE / "概念_R2为负.png", dpi=150)

print("done")
print(f"图1 SSE={sse:.3f}")
print(f"图2 剩余振幅={np.abs(平均).max():.3f}")
print(f"图3 段长={L}, SSE_LOCF={sse_locf:.0f}, SS_tot={sstot:.0f}, R2={1-sse_locf/sstot:.3f}")
