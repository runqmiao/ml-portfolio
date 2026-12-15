# -*- coding: utf-8 -*-
"""107_diag_batch.py —— 新算例数据的可信度体检。

检查三件事：
  1) 共振增长是否与旧算例同量级（同帧进出对超分无害，但要确认不是数值发散）；
  2) 末段是否已饱和（不饱和说明算例还没进入统计稳态）；
  3) |u| 的量级是否与强迫振幅同向（R08 强迫最强，若响应反而最小就有问题）。

用法：107_diag_batch.py
输出：results/batch_diag.json + 终端表
"""
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
ML = os.path.join(PROJ, "data", "ml")
R = os.path.join(PROJ, "results")

CASES = ["schism_2dv_r06gz", "schism_2dv_r06gz_k1amp", "schism_2dv_nw8",
         "schism_2dv_r05", "schism_2dv_jmnw3",
         "schism_2dv_r02", "schism_2dv_r01", "schism_2dv_r08", "schism_2dv_l13",
         "schism_2dv_r03", "schism_2dv_r07", "schism_2dv_l8", "schism_2dv_l9"]
import sys as _sys
if len(_sys.argv) > 1:              # 命令行给了算例就只跑这些
    CASES = _sys.argv[1:]

out = {}
print("%-24s %5s %6s %6s %8s %8s %7s %7s" % ("算例", "T", "L/km", "Hmin", "|u|99@4d", "|u|99@末", "增长", "末段变异"))
for c in CASES:
    p = os.path.join(ML, c + ".npz")
    if not os.path.exists(p):
        print("%-24s 缺失" % c)
        continue
    d = np.load(p)
    u, t = d["u"], d["t"]
    x, H = d["x_km"], d["H"]
    # 每一帧全场 99 分位，避免单点噪声
    q = np.array([np.percentile(np.abs(u[i]), 99) for i in range(u.shape[0])])
    i4 = int(np.argmin(np.abs(t - 4.0)))
    q4, qe = q[i4], q[-3:].mean()
    tail = q[-15:]                       # 最后 15 帧的相对变异
    cv = float(np.std(tail) / np.mean(tail))
    out[c] = dict(T=int(u.shape[0]), L=float(x[-1]), Hmin=float(H.min()), Hmax=float(H.max()),
                  q99_t4=float(q4), q99_end=float(qe), growth=float(qe / q4), tail_cv=cv)
    print("%-24s %5d %6.0f %6.0f %8.3f %8.3f %6.2fx %6.1f%%"
          % (c, u.shape[0], x[-1], H.min(), q4, qe, qe / q4, 100 * cv))

json.dump(out, open(os.path.join(R, "batch_diag.json"), "w"), ensure_ascii=False, indent=1)
print("\n已写 results/batch_diag.json")

# ---- 附图：|u|99 随时间的演化（绝对值 + 按 t=4 d 归一）----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
rcParams["axes.unicode_minus"] = False

fig, axs = plt.subplots(1, 2, figsize=(12.0, 4.5))
cmap = plt.get_cmap("tab10")
for k, c in enumerate([c for c in CASES if c in out]):
    d = np.load(os.path.join(ML, c + ".npz"))
    u, t = d["u"], d["t"]
    q = np.array([np.percentile(np.abs(u[i]), 99) for i in range(u.shape[0])])
    lab = c.replace("schism_2dv_", "")
    axs[0].plot(t, q, lw=1.4, color=cmap(k % 10), label=lab)
    axs[1].plot(t, q / q[np.argmin(np.abs(t - 4.0))], lw=1.4, color=cmap(k % 10), label=lab)
axs[0].set_xlabel("时间 / d"); axs[0].set_ylabel(r"全场 $|u|_{99}$ / (m s$^{-1}$)")
axs[0].set_title("斜压速度 99 分位随时间", fontsize=10); axs[0].grid(alpha=0.25)
axs[0].legend(fontsize=7, ncol=2)
axs[1].set_xlabel("时间 / d"); axs[1].set_ylabel("相对 4 d 的倍数")
axs[1].set_title("按各自 4 d 值归一：增长/衰减一目了然", fontsize=10); axs[1].grid(alpha=0.25)
axs[1].axvline(6.5, ls=":", c="k", lw=1); axs[1].text(6.55, 0.2, "训练截止 6.5 d", fontsize=7)
fig.suptitle("九个算例的时间演化体检（8 天、无海绵、底摩擦 0.0025）", fontsize=11.5)
fig.tight_layout()
fig.savefig(os.path.join(R, "batch_diag.png"), dpi=160, bbox_inches="tight")
print("已写 results/batch_diag.png")
