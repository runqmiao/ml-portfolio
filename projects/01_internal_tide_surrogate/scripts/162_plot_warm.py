# -*- coding: utf-8 -*-
"""162_plot_warm.py —— spin-up 截断前后 LSTM 自由运行的对比图。

数据来自 161_lstm_warm.py：data/ml/warm_lstm_tja1_w0.npz（不截断）
                            data/ml/warm_lstm_tja1_w30.npz（丢掉前 30 帧）
"""
import os, argparse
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


def load(w):
    f = os.path.join(PROJ, "data", "ml", "warm_lstm_tja1_w%d.npz" % w)
    return np.load(f) if os.path.exists(f) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dt", type=float, default=7.5 / 119)
    args = ap.parse_args()
    d0, d30 = load(0), load(30)
    if d0 is None or d30 is None:
        print("缺 npz，请先跑 161_lstm_warm.py --warm 0 和 --warm 30")
        return

    fig = plt.figure(figsize=(17, 9.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=.32, wspace=.26)

    # (a) 逐帧相对误差
    ax = fig.add_subplot(gs[0, 0])
    for d, lab, c in [(d0, "不截断 (warm=0)", "b"), (d30, "截断 30 帧 (warm=30)", "r")]:
        k = int(d["k"]); m = int(d["warm"])
        tt = (np.arange(len(d["rel_fr"])) + k + m) * args.dt
        ax.plot(tt, d["rel_fr"], c + "-", lw=1.5, label=lab)
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.set_xlabel("时间 (天)"); ax.set_ylabel("逐帧相对误差")
    ax.set_title("自由运行：相对误差"); ax.legend(fontsize=8.5); ax.grid(alpha=.3)
    ax.set_ylim(0, max(d0["rel_fr"].max(), 1.6))

    # (b) 逐帧空间相关
    ax = fig.add_subplot(gs[0, 1])
    for d, lab, c in [(d0, "不截断", "b"), (d30, "截断 30 帧", "r")]:
        k = int(d["k"]); m = int(d["warm"])
        ax.plot((np.arange(len(d["cor_fr"])) + k + m) * args.dt, d["cor_fr"], c + "-", lw=1.5, label=lab)
    ax.set_xlabel("时间 (天)"); ax.set_ylabel("逐帧空间相关")
    ax.set_title("自由运行：空间结构"); ax.legend(fontsize=8.5); ax.grid(alpha=.3)
    ax.set_ylim(0, 1)

    # (c) 汇总柱状
    ax = fig.add_subplot(gs[0, 2])
    w = .34
    xs = np.arange(2)
    rel0, rel30 = d0["rel_fr"].mean(), d30["rel_fr"].mean()
    co0, co30 = d0["cor_fr"].mean(), d30["cor_fr"].mean()
    ax.bar(xs - w / 2, [rel0, co0], w, color="b", alpha=.75, label="warm=0")
    ax.bar(xs + w / 2, [rel30, co30], w, color="r", alpha=.75, label="warm=30")
    for i, (a, b) in enumerate([(rel0, rel30), (co0, co30)]):
        ax.text(i - w / 2, a + .03, "%.3f" % a, ha="center", fontsize=9)
        ax.text(i + w / 2, b + .03, "%.3f" % b, ha="center", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels(["相对误差", "空间相关"])
    ax.set_title("自由运行总体指标"); ax.legend(fontsize=8.5); ax.grid(alpha=.3, axis="y")

    # (d)(e) 中层断面平均时序
    for j, (d, lab) in enumerate([(d0, "不截断 (含 spin-up)"), (d30, "截断 30 帧")]):
        ax = fig.add_subplot(gs[1, j])
        true, fr = d["true"], d["fr"]
        iz = true.shape[2] // 2
        m = int(d["warm"])
        tt = (np.arange(true.shape[0]) + m) * args.dt
        ax.plot(tt, true[:, :, iz].mean(1), "k-", lw=2.2, label="SCHISM")
        ax.plot(tt, fr[:, :, iz].mean(1), "r--", lw=1.5, label="LSTM 自由运行")
        k = int(d["k"])
        ax.axvspan(tt[0], tt[k - 1], color="orange", alpha=.25, label="真值起手")
        ax.set_xlabel("时间 (天)"); ax.set_ylabel("中层断面平均 u (m/s)")
        ax.set_title(lab); ax.legend(fontsize=8.5); ax.grid(alpha=.3)

    # (f) 散点对比
    ax = fig.add_subplot(gs[1, 2])
    for d, lab, c in [(d0, "warm=0", "b"), (d30, "warm=30", "r")]:
        k = int(d["k"])
        A = d["true"][k:].ravel(); B = d["fr"][k:].ravel()
        idx = np.random.default_rng(0).choice(len(A), min(4000, len(A)), replace=False)
        rr = np.corrcoef(A, B)[0, 1]
        ax.scatter(A[idx], B[idx], s=4, alpha=.22, c=c, label="%s r=%.3f" % (lab, rr))
    lim = [0, max(d0["true"].max(), d30["true"].max()) * 1.05]
    ax.plot(lim, lim, "k--", lw=1.1); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("SCHISM |u|"); ax.set_ylabel("LSTM |u|")
    ax.set_title("检验时刻散点"); ax.legend(fontsize=8.5, markerscale=3); ax.grid(alpha=.3)

    plt.suptitle("LSTM 自由运行：丢掉 spin-up 段（前 2 天）前后的差别", fontsize=13, y=.975)
    o = os.path.join(PROJ, "results", "lstm_spinup_compare.png")
    plt.savefig(o, dpi=135, bbox_inches="tight")
    print("已写", o)
    print("\n%-12s %10s %10s %10s" % ("", "相对误差", "空间相关", "RMSE"))
    for lab, d in [("warm=0", d0), ("warm=30", d30)]:
        print("%-12s %10.3f %10.3f %10.4f"
              % (lab, d["rel_fr"].mean(), d["cor_fr"].mean(),
                 np.sqrt(((d["fr"][int(d["k"]):] - d["true"][int(d["k"]):]) ** 2).mean())))
        print("%-12s %10.3f %10.3f %10.4f   ← teacher forcing"
              % ("", d["rel_tf"].mean(), d["cor_tf"].mean(),
                 np.sqrt(((d["tf"][int(d["k"]):] - d["true"][int(d["k"]):]) ** 2).mean())))


if __name__ == "__main__":
    main()
