# -*- coding: utf-8 -*-
"""178_plot_selfout.py —— 自输出微调 vs 基线，四面板对照。

对比对象：
  基线  data/ml/multi_lstm_r09_dmd_h6_x.npz      （170，free R² 0.777）
  微调  data/ml/multi_lstm_r09_dmd_h6_selfout.npz（177）

面板：
 (a) R² 柱：teacher / free，两组
 (b) 空间相关随时间：两条 free 曲线 + 0.8 参考线
 (c) 分段相对误差：基线 vs 微调
 (d) 垂向 tf/free 比值（三段区段），基线 vs 微调 —— 这条最能说明"输入分布"是否被修好

用法：MPLCONFIGDIR=/tmp/mplfix python 178_plot_selfout.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
RES = os.path.join(PROJ, "results")
fp = "/System/Library/Fonts/PingFang.ttc"
if os.path.exists(fp):
    font_manager.fontManager.addfont(fp)
for cand in ["/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
             "/System/Library/Fonts/STHeiti Medium.ttc",
             "/System/Library/Fonts/Hiragino Sans GB.ttc"]:
    if os.path.exists(cand):
        font_manager.fontManager.addfont(cand)
plt.rcParams["font.family"] = ["Arial Unicode MS", "PingFang SC", "Heiti SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def r2(p, q):
    return 1 - ((p - q) ** 2).sum() / ((q - q.mean()) ** 2).sum()


def load(name):
    f = os.path.join(PROJ, "data", "ml", name)
    return np.load(f) if os.path.exists(f) else None


base = load("multi_lstm_r09_dmd_h6_x.npz")
so = load("multi_lstm_r09_dmd_h6_selfout.npz")
mix0 = load("multi_lstm_r09_dmd_h6_so0.npz")
if so is None:
    raise SystemExit("缺 selfout.npz，先跑 177")

u = so["true"]; k = int(so["k"])
fr_b, fr_s = base["fr"], so["fr"]
tf_b, tf_s = base["tf"], so["tf"]
xk = so["x_km"]

fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))

# (a) R² 柱
a = ax[0, 0]
def tf_r2(tf):
    if tf.ndim != 3: return np.nan
    nb = min(len(tf), len(u) - k)
    return r2(tf[:nb].ravel(), u[k:k + nb].ravel())
vals = [[tf_r2(tf_b), tf_r2(tf_s)],
        [r2(fr_b[k:].ravel(), u[k:].ravel()), r2(fr_s[k:].ravel(), u[k:].ravel())]]
x = np.arange(2); w = 0.34
a.bar(x - w / 2, vals[0], w, label="teacher forcing", color="#7aa6c2")
a.bar(x + w / 2, vals[1], w, label="自由运行", color="#c25b56")
for i in range(2):
    for j, v in enumerate(vals[i]):
        a.text(i + (j - 0.5) * w, v + 0.012, "%.3f" % v, ha="center", fontsize=9)
a.set_xticks(x); a.set_xticklabels(["基线 (170)", "自输出微调 (177)"])
a.set_ylabel("R²"); a.set_ylim(0, 1.05); a.legend(fontsize=8, loc="lower right")
a.set_title("(a) R²：微调是否抬高了自由运行", fontsize=10)
a.grid(alpha=0.3, axis="y")

# (b) 相关随时间
b = ax[0, 1]
cb, cs = base["cor_fr"], so["cor_fr"]
b.plot(np.arange(len(cb)) + k, cb, lw=1.6, label="基线", color="#7aa6c2")
b.plot(np.arange(len(cs)) + k, cs, lw=1.6, label="自输出 mix=.5", color="#c25b56")
if mix0 is not None:
    b.plot(np.arange(len(mix0["cor_fr"])) + k, mix0["cor_fr"], lw=1.3, ls="--", label="对照 mix=0", color="#8a8a8a")
b.axhline(0.8, ls="--", lw=1, color="gray")
b.text(len(cb) * 0.6, 0.81, "0.8", fontsize=8, color="gray")
b.set_xlabel("帧"); b.set_ylabel("空间相关"); b.legend(fontsize=8)
b.set_title("(b) 空间相关随预报时长", fontsize=10); b.grid(alpha=0.3)

# (c) 分段相对误差
c = ax[1, 0]
segs = [(0, 10), (10, 20), (20, 40), (40, 60), (60, 90)]
mb, ms = [], []
for s0, s1 in segs:
    s1 = min(s1, len(cb))
    if s0 < s1:
        mb.append(base["rel_fr"][s0:s1].mean()); ms.append(so["rel_fr"][s0:s1].mean())
x = np.arange(len(mb)); w = 0.36
c.bar(x - w / 2, mb, w, label="基线", color="#7aa6c2")
c.bar(x + w / 2, ms, w, label="微调", color="#c25b56")
c.set_xticks(x); c.set_xticklabels(["%d–%d" % (s0 + k, min(s1, len(cb)) + k) for s0, s1 in segs if s0 < min(s1, len(cb))], fontsize=8)
c.set_ylabel("相对误差"); c.legend(fontsize=8)
c.set_title("(c) 分段相对误差", fontsize=10); c.grid(alpha=0.3, axis="y")

# (d) 垂向 tf/free 比值（按 x 分段，逐层中位数）
d = ax[1, 1]
for name, tfv, frv, col, ls in [("基线", tf_b, fr_b, "#7aa6c2", "-"), ("微调", tf_s, fr_s, "#c25b56", "-")]:
    if tfv is None:
        continue
    nz = u.shape[2]
    for xi in range(3):
        lo, hi = [(50, 100), (100, 150), (150, 200)][xi]
        i0 = np.searchsorted(xk, lo); i1 = np.searchsorted(xk, hi)
        if i1 <= i0:
            continue
        # 逐帧逐层比值的中位数（跳过第 0 层）
        nb = min(len(tfv), len(frv), len(u) - k)
        r_tf = np.zeros(nz - 1); r_fr = np.zeros(nz - 1)
        for j in range(1, nz):
            q = u[k:k + nb, i0:i1, j].ravel()
            p1 = tfv[:nb, i0:i1, j].ravel() if tfv.ndim == 3 else None
            p2 = frv[k:k + nb, i0:i1, j].ravel()
            r_tf[j - 1] = np.median(np.abs(p1) / (np.abs(q) + 1e-9)) if p1 is not None else np.nan
            r_fr[j - 1] = np.median(np.abs(p2) / (np.abs(q) + 1e-9))
        d.plot(r_tf, np.arange(1, nz), ls=ls, lw=1.3, color=col, alpha=0.6)
        d.plot(r_fr, np.arange(1, nz), ls=ls, lw=1.8, color=col,
               label=("%s free" % name) if xi == 0 else None)
d.axvline(1.0, ls="--", lw=1, color="gray")
d.set_xlabel("预测 / 真值（逐层中位数）"); d.set_ylabel("垂向层号")
d.set_title("(d) 垂向比值（细线=teacher，粗线=free）", fontsize=10)
d.legend(fontsize=8); d.grid(alpha=0.3, axis="x")

plt.tight_layout()
out = os.path.join(RES, "selfout_compare_r09.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
print("已写", out)
