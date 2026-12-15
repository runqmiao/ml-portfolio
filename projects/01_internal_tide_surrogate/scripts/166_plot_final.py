# -*- coding: utf-8 -*-
"""166_plot_final.py —— 两个断面上的完整链条：基线 → 丢 spin-up → 多步训练。

数据：
  r09   warm_lstm_r09_celt_w0 / _celt_w30 / _dmd_w30 + multi_lstm_r09_dmd_h6
  tja1  warm_lstm_tja1_celt_w0 / _celt_w30 / _dmd_w30 + multi_lstm_tja1_celt_h6
"""
import os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
for _p in ['/System/Library/Fonts/PingFang.ttc']:
    try: _fm.fontManager.addfont(_p)
    except Exception: pass
plt.rcParams['font.sans-serif'] = ['PingFang SC', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
ML = os.path.join(PROJ, "data", "ml")


def r2(p, q):
    return 1 - ((p - q) ** 2).sum() / ((q - q.mean()) ** 2).sum()


def load(name):
    f = os.path.join(ML, name)
    return np.load(f) if os.path.exists(f) else None


def curve(d, tag, ax_e, ax_c, dt, col, ls, lw=1.5, alpha=1.0):
    m = int(d["warm"]); k = int(d["k"])
    tt = (np.arange(len(d["rel_fr"])) + k + m) * dt
    ax_e.plot(tt, d["rel_fr"], c=col, ls=ls, lw=lw, alpha=alpha, label=tag)
    ax_c.plot(tt, d["cor_fr"], c=col, ls=ls, lw=lw, alpha=alpha, label=tag)


def main():
    fig = plt.figure(figsize=(17.2, 10.2))
    gs = fig.add_gridspec(2, 3, hspace=.34, wspace=.28)

    # ---------- 上排：r09 ----------
    dt = 7.94 / 126
    ax_e = fig.add_subplot(gs[0, 0]); ax_c = fig.add_subplot(gs[0, 1])
    rows = [
        ("warm_lstm_r09_celt_w0.npz",  "单步 · 不截断",           "lightgray", "-",  1.6),
        ("warm_lstm_r09_celt_w30.npz", "单步 · 截断",             "steelblue", "--", 1.5),
        ("warm_lstm_r09_dmd_w30.npz",  "单步 · 截断 + DMD 骨架",  "orange",    "-",  1.4),
        ("multi_lstm_r09_celt_h6.npz", "多步(h=6) · 截断 + CELT", "crimson",   ":",  1.5),
        ("multi_lstm_r09_dmd_h6.npz",  "多步(h=6) · 截断 + DMD",  "crimson",   "-",  2.0),
    ]
    ds9, labs = [], []
    for f, lab, c, ls, lw in rows:
        d = load(f)
        if d is None: print("缺", f); continue
        ds9.append(d); labs.append(lab)
        curve(d, lab, ax_e, ax_c, dt, c, ls, lw)
    ax_e.axhline(1.0, color="gray", ls=":", lw=1)
    ax_e.set_xlabel("时间 (天)"); ax_e.set_ylabel("逐帧相对误差")
    ax_e.set_title("R09 留出断面：相对误差"); ax_e.legend(fontsize=8); ax_e.grid(alpha=.3)
    ax_e.set_ylim(0, 1.15)
    ax_c.set_xlabel("时间 (天)"); ax_c.set_ylabel("逐帧空间相关")
    ax_c.set_title("R09 留出断面：空间结构"); ax_c.legend(fontsize=8); ax_c.grid(alpha=.3)
    ax_c.set_ylim(0, 1)

    # r09 R² 柱
    ax = fig.add_subplot(gs[0, 2])
    xs = np.arange(len(ds9)); w = .36
    tfv = [r2(d["tf"][int(d["k"]):].ravel(), d["true"][int(d["k"]):].ravel()) for d in ds9]
    frv = [r2(d["fr"][int(d["k"]):].ravel(), d["true"][int(d["k"]):].ravel()) for d in ds9]
    ax.bar(xs - w / 2, tfv, w, color="lightgray", edgecolor="k", lw=.6, label="teacher forcing")
    ax.bar(xs + w / 2, frv, w, color="steelblue", edgecolor="k", lw=.6, label="自由运行")
    for i in range(len(xs)):
        ax.text(xs[i] - w / 2, tfv[i] + .015, "%.3f" % tfv[i], ha="center", fontsize=7.5)
        ax.text(xs[i] + w / 2, frv[i] + .015, "%.3f" % frv[i], ha="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks(xs); ax.set_xticklabels(["基线", "截断", "DMD", "多步\nCELT", "多步\nDMD"][:len(xs)], fontsize=8.5)
    ax.set_ylabel("R²"); ax.set_ylim(0, 1.12); ax.set_title("R09：R² 单步 vs 自由运行")
    ax.legend(fontsize=8.5); ax.grid(alpha=.3, axis="y")

    # ---------- 下排：tja1 ----------
    dt2 = 7.50 / 119
    ax_e2 = fig.add_subplot(gs[1, 0]); ax_c2 = fig.add_subplot(gs[1, 1])
    rows2 = [
        ("warm_lstm_tja1_celt_w0.npz",  "单步 · 不截断",          "lightgray", "-",  1.6),
        ("warm_lstm_tja1_celt_w30.npz", "单步 · 截断",            "steelblue", "--", 1.5),
        ("warm_lstm_tja1_dmd_w30.npz",  "单步 · 截断 + DMD 骨架", "orange",    "-",  1.4),
        ("multi_lstm_tja1_celt_h6.npz", "多步(h=6) · 截断 + CELT", "crimson",  "-",  2.0),
    ]
    ds1, labs1 = [], []
    for f, lab, c, ls, lw in rows2:
        d = load(f)
        if d is None: print("缺", f); continue
        ds1.append(d); labs1.append(lab)
        curve(d, lab, ax_e2, ax_c2, dt2, c, ls, lw)
    ax_e2.axhline(1.0, color="gray", ls=":", lw=1)
    ax_e2.set_xlabel("时间 (天)"); ax_e2.set_ylabel("逐帧相对误差")
    ax_e2.set_title("TJA1 留出断面：相对误差"); ax_e2.legend(fontsize=8); ax_e2.grid(alpha=.3)
    ax_e2.set_ylim(0, 1.5)
    ax_c2.set_xlabel("时间 (天)"); ax_c2.set_ylabel("逐帧空间相关")
    ax_c2.set_title("TJA1 留出断面：空间结构"); ax_c2.legend(fontsize=8); ax_c2.grid(alpha=.3)
    ax_c2.set_ylim(-.2, 1)

    ax = fig.add_subplot(gs[1, 2])
    xs = np.arange(len(ds1)); w = .36
    tfv2 = [r2(d["tf"][int(d["k"]):].ravel(), d["true"][int(d["k"]):].ravel()) for d in ds1]
    frv2 = [r2(d["fr"][int(d["k"]):].ravel(), d["true"][int(d["k"]):].ravel()) for d in ds1]
    ax.bar(xs - w / 2, tfv2, w, color="lightgray", edgecolor="k", lw=.6, label="teacher forcing")
    ax.bar(xs + w / 2, frv2, w, color="salmon", edgecolor="k", lw=.6, label="自由运行")
    for i in range(len(xs)):
        ax.text(xs[i] - w / 2, tfv2[i] + .015, "%.3f" % tfv2[i], ha="center", fontsize=7.5)
        ax.text(xs[i] + w / 2, max(frv2[i], 0) + .015, "%.3f" % frv2[i], ha="center",
                fontsize=7.5, fontweight="bold")
    ax.set_xticks(xs); ax.set_xticklabels(["基线", "截断", "DMD", "多步\nCELT", "多步\nDMD"][:len(xs)], fontsize=8.5)
    ax.set_ylabel("R²"); ax.set_title("TJA1：R² 单步 vs 自由运行")
    ax.legend(fontsize=8.5); ax.grid(alpha=.3, axis="y")
    ax.set_ylim(min(-1.4, min(frv2) * .95), 1.12)
    ax.axhline(0, color="k", lw=.8)

    plt.suptitle("两个留出断面上的完整链条：数据口径 → 骨架 → 训练方式", fontsize=13, y=.972)
    o = os.path.join(PROJ, "results", "final_chain.png")
    plt.savefig(o, dpi=135, bbox_inches="tight")
    print("已写", o)

    print("\n%-8s %-24s %8s %10s %10s %10s"
          % ("断面", "配置", "R²(tf)", "R²(free)", "相关(free)", "相对误差"))
    for case, ds, labs in [("r09", ds9, labs), ("tja1", ds1, labs1)]:
        for d, lab in zip(ds, labs):
            k = int(d["k"])
            print("%-8s %-24s %8.3f %10.3f %10.3f %10.3f"
                  % (case, lab,
                     r2(d["tf"][k:].ravel(), d["true"][k:].ravel()),
                     r2(d["fr"][k:].ravel(), d["true"][k:].ravel()),
                     d["cor_fr"].mean(), d["rel_fr"].mean()))


if __name__ == "__main__":
    main()
