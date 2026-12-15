# -*- coding: utf-8 -*-
"""沿程 M2 振幅衰减与相位滞后：证明站点是「一条传播链」，不是「一张相似性图」。"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

BASE = Path(__file__).resolve().parent

# RKM 来自 Moftakhari et al. 2016 (JGR Oceans) 的站位表；振幅/相位由本项目 7 年序列实算
站 = ["Astoria", "Longview", "St Helens", "Vancouver"]
rkm = np.array([29, 107, 138, 172])
amp = np.array([0.940, 0.429, 0.254, 0.206])
lag = np.array([0.0, 2.71, 4.13, 5.50])   # 相对 Astoria 的 M2 相位时延

fig, ax1 = plt.subplots(figsize=(9.6, 5.4))
ax2 = ax1.twinx()

ax1.plot(rkm, amp, "o-", color="#2f6fa8", lw=2, ms=8, label="M2 振幅")
ax2.plot(rkm, lag, "s--", color="#c0504d", lw=2, ms=7, label="相对 Astoria 的时延")

off1 = [(8, 8), (14, 18), (-18, 12), (-50, 12)]
off2 = [(10, 12), (-46, -14), (-26, 10), (-44, -4)]
for x, y, s, o in zip(rkm, amp, 站, off1):
    ax1.annotate(f"{s}\n{y:.2f} m", (x, y), textcoords="offset points", xytext=o,
                 fontsize=9, color="#2f6fa8")
for x, y, o in zip(rkm, lag, off2):
    ax2.annotate(f"{y:.1f} h", (x, y), textcoords="offset points", xytext=o,
                 fontsize=9, color="#c0504d")

ax1.set_xlabel("沿河道距离 RKM（km，0 = 河口口门）")
ax1.set_ylabel("M2 振幅 (m)", color="#2f6fa8")
ax2.set_ylabel("相对 Astoria 的 M2 时延 (h)", color="#c0504d")
ax1.tick_params(axis="y", colors="#2f6fa8")
ax2.tick_params(axis="y", colors="#c0504d")
ax1.set_ylim(0, 1.05)
ax2.set_ylim(0, 6.2)
ax1.grid(alpha=0.25, lw=0.5)
ax1.set_title("沿程 143 km：M2 振幅衰减到 22%，相位滞后 5.5 h（表观波速约 26 km/h）", fontsize=12)
fig.tight_layout()
out = BASE / "概念_沿程振幅与相位.png"
fig.savefig(out, dpi=150)
print("saved", out)
