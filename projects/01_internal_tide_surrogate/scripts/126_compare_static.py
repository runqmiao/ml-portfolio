# -*- coding: utf-8 -*-
"""静态修正场 A/B：四面板（总误差散点 / 扰动误差散点 / 分频段增量 / 学到的静态场）"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["PingFang HK", "Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

R = "results"
BANDS = ["LOW", "M2", "M4", "HIGH"]
BLAB = {"LOW": "低频", "M2": "M2", "M4": "M4", "HIGH": "高频"}


def load(suf):
    p = os.path.join(R, "band_metrics%s.json" % suf)
    return json.load(open(p)) if os.path.exists(p) else {}


def pairs(sa, sb, seed):
    A, B = load(sa), load(sb)
    out = []
    for c in A:
        if c == "_mean" or c not in B:
            continue
        out.append((c, A[c], B[c], seed))
    return out


DATA = pairs("_sta", "_sta_ctl", 0) + pairs("_sta_s1", "_sta_ctl_s1", 1)
short = lambda c: c.replace("schism_2dv_", "")

fig, ax = plt.subplots(2, 2, figsize=(13.5, 10.2))

# A 总误差
for a, key, ttl in [(ax[0, 0], "w_relL2", "（a）体积加权总误差"), (ax[0, 1], "w_relL2_anom", "（b）扰动分量误差")]:
    for seed, mk, col in [(0, "o", "#c0392b"), (1, "s", "#2c6fbb")]:
        xs = [100 * b[key] for c, s, b, sd in DATA if sd == seed]
        ys = [100 * s[key] for c, s, b, sd in DATA if sd == seed]
        a.scatter(xs, ys, marker=mk, s=95, c=col, edgecolor="w", lw=1.2,
                  label="seed %d" % seed, zorder=3)
    lim = [min(a.get_xlim()[0], a.get_ylim()[0]), max(a.get_xlim()[1], a.get_ylim()[1])]
    a.plot(lim, lim, "k--", lw=1, alpha=.6, zorder=1)
    a.set_xlabel("无静态（对照）%"); a.set_ylabel("加静态修正场 %")
    a.set_title(ttl + "：对角线下方＝静态更好", fontsize=11)
    a.legend(fontsize=9); a.grid(alpha=.25)
    for a in [ax[0, 0], ax[0, 1]]:
        pass
for c, s, b, sd in DATA:
    ax[0, 0].annotate(short(c) + ("_s%d" % sd), (100 * b["w_relL2"], 100 * s["w_relL2"]),
                      fontsize=7.2, xytext=(3, 3), textcoords="offset points", alpha=.75)

# B 分频段增量
w = 0.35
for i, (seed, col) in enumerate([(0, "#c0392b"), (1, "#2c6fbb")]):
    dd = [(c, s, b) for c, s, b, sd in DATA if sd == seed]
    vals = [np.mean([100 * (s["bands"][bd]["relL2"] - b["bands"][bd]["relL2"]) for c, s, b in dd]) for bd in BANDS]
    ax[1, 0].bar(np.arange(4) + (i - .5) * w, vals, w, color=col, alpha=.85,
                 label="seed %d（n=%d 断面均值）" % (seed, len(dd)))
ax[1, 0].axhline(0, c="k", lw=1)
ax[1, 0].set_xticks(range(4)); ax[1, 0].set_xticklabels([BLAB[b] for b in BANDS])
ax[1, 0].set_ylabel("Δ 带内相对误差（静态−对照，%）")
ax[1, 0].set_title("（c）分频段：负值＝静态更好", fontsize=11)
ax[1, 0].legend(fontsize=9); ax[1, 0].grid(alpha=.25, axis="y")

# C 同一个静态场
import torch
f = os.path.join(R, "static", "model_sta_t_3.pt")
sd = torch.load(f, map_location="cpu")
st = sd["static"].numpy().squeeze()
d = np.load(os.path.join("data", "ml", "schism_2dv_nw8.npz"))
x = d["x_km"]; H = d["H"]; nz = st.shape[1]
sig = (np.arange(nz) + .5) / nz
Z = -H[:, None] * sig[None, :]
v = float(np.percentile(np.abs(st), 99.3))
XX = np.repeat(x[:, None], st.shape[1], axis=1)
pc = ax[1, 1].pcolormesh(XX, Z, st, cmap="RdBu_r", vmin=-v, vmax=v, shading="nearest")
cb = fig.colorbar(pc, ax=ax[1, 1], pad=.02); cb.set_label("修正量（归一化残差单位）")
ax[1, 1].plot(x, -H, "k", lw=1)
ax[1, 1].set_xlabel("离岸距离 x (km)"); ax[1, 1].set_ylabel("z (m)")
ax[1, 1].set_title("（d）学到的静态场（nw8，std %.3f，色标取 |·| 99.3 分位）" % st.std(), fontsize=11)

fig.suptitle("可学习静态修正场 A/B：总误差几乎不变，扰动与 M4 变好", fontsize=13.5)
fig.tight_layout(rect=[0, 0, 1, .965])
fig.savefig(os.path.join(R, "static_ab.png"), dpi=170, bbox_inches="tight")
fig.savefig(os.path.join(R, "static_ab.pdf"), bbox_inches="tight")
print("已保存 results/static_ab.png / .pdf")

# 控制台摘要
for c, s, b, sd in DATA:
    print("s%d %-10s 总 %5.2f/%5.2f 扰动 %5.2f/%5.2f M4 %5.1f/%5.1f" % (
        sd, short(c), 100 * s["w_relL2"], 100 * b["w_relL2"], 100 * s["w_relL2_anom"],
        100 * b["w_relL2_anom"], 100 * s["bands"]["M4"]["relL2"], 100 * b["bands"]["M4"]["relL2"]))
