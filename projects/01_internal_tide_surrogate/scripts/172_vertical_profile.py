# -*- coding: utf-8 -*-
"""172_vertical_profile.py —— 垂向振幅剖面，把 teacher forcing 与自由运行分开看。

为什么必须重画
--------------
9.11 里写的「中段 50–150 km 预测 0.24–0.34、真值 0.04–0.10、放大 3–6 倍」是误读：
那是把整段所有垂向层平均后看的结果；真正的放大只出现在**单个层**（53% 深度的节点层），
而该段全层平均比值其实是 0.99。

正确的看法是逐层比：

* 50–100 km：第 8 层（53% 深度）真值 0.062 是振幅节点低谷，模型填平了 → 该层 3.5 倍，
  但上下相邻层都准（1.0–1.2）
* 100–150 km：表层比值 0.4–0.65（低估），中下层 0.8–1.0
* 150–200 km：**所有层 0.65–0.88，系统性低估 35%**

所以「模型在该安静的地方不安静」这个结论要撤回，真正的问题是：
**强信号区（浅端）系统性衰减，以及垂向节点结构被抹平。**

本图还要回答一个关键问题：这个衰减是「训练没学好」还是「外推累积」？
办法是把 teacher forcing 的剖面一起画上——若 tf 接近 1.0 而 free 只有 0.66，
就证明是自回归累积衰减，不是欠拟合。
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
ML = os.path.join(PROJ, "data", "ml")
F_M2 = 1.0 / (12.42 / 24.0)


def m2_amp(u, t):
    om = 2 * np.pi / F_M2 if False else 2 * np.pi / (12.42 / 24)
    X = np.stack([np.cos(om * t), np.sin(om * t)], 1)
    B = np.linalg.lstsq(X, u.reshape(len(t), -1), rcond=None)[0]
    return np.hypot(B[0], B[1]).reshape(u.shape[1], u.shape[2])


def pratio(a_t, a_p):
    """逐层比值的中位数，跳过海面（z/H=0 处 u≡0）。"""
    r = a_p / np.maximum(a_t, 1e-6)
    return float(np.median(r[1:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="r09")
    ap.add_argument("--npz", default="multi_lstm_r09_dmd_h6_x.npz")
    args = ap.parse_args()

    s = np.load(os.path.join(ML, "schism_2dv_%s.npz" % args.case))
    z = np.load(os.path.join(ML, args.npz))
    true, fr, tf, k, warm = z["true"], z["fr"], z["tf"], int(z["k"]), int(z["warm"])
    T, nx, nzs = true.shape
    xk = s["x_km"]
    t = s["t"][warm:][:T]
    nw_tf = (len(np.flatnonzero(np.abs(tf).sum((1, 2)) > 0)) - k)
    nw_tf = min(nw_tf, T - k)

    # 深度坐标：用断面上中点的 H 换算归一化深度
    H = s["H"]
    zz = np.linspace(0, 1, nzs)

    segs = [(50, 100), (100, 150), (150, 200)]
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.6),
                             gridspec_kw=dict(width_ratios=[1, 1, 1, 1.15], wspace=.28))

    print("剖面比值（全时段 M2 振幅，逐层）")
    for ax, (a, b) in zip(axes[:3], segs):
        ix = np.where((xk >= a) & (xk < b))[0]
        at = m2_amp(true[k:][:, ix], t[k:])
        af = m2_amp(fr[k:][:, ix], t[k:])
        atf = m2_amp(tf[k:k + nw_tf][:, ix], t[k:k + nw_tf])
        ax.plot(at.mean(0), zz, "k-o", lw=2, ms=4.5, label="SCHISM 真值")
        ax.plot(atf.mean(0), zz, "g--s", lw=1.4, ms=3.6, label="teacher forcing")
        ax.plot(af.mean(0), zz, "r--^", lw=1.5, ms=4, label="自由运行")
        ax.set_ylim(1, 0); ax.set_xlabel("M2 振幅")
        ax.set_ylabel("归一化深度 z/H" if a == 50 else "")
        ax.set_title("%d–%d km" % (a, b)); ax.grid(alpha=.3); ax.legend(fontsize=8.5)
        r_free = pratio(at.mean(0), af.mean(0))
        r_tf = pratio(at.mean(0), atf.mean(0))
        print("  %3d–%3d km：free 比值 %.2f    teacher 比值 %.2f" % (a, b, r_free, r_tf))
        ax.text(.97, .04, "free %.2f / tf %.2f" % (r_free, r_tf),
                transform=ax.transAxes, ha="right", fontsize=9,
                bbox=dict(fc="white", ec="0.7", alpha=.9))

    # 第 4 格：三段 × 两种模式的比值柱
    ax = axes[3]
    wd = .36
    for j, (a, b) in enumerate(segs):
        ix = np.where((xk >= a) & (xk < b))[0]
        at = m2_amp(true[k:][:, ix], t[k:])
        af = m2_amp(fr[k:][:, ix], t[k:])
        atf = m2_amp(tf[k:k + nw_tf][:, ix], t[k:k + nw_tf])
        r = [pratio(at.mean(0), atf.mean(0)), pratio(at.mean(0), af.mean(0))]
        ax.bar([j - wd / 2, j + wd / 2], r, wd, color=["tab:green", "tab:red"],
               label=["teacher forcing", "自由运行"] if j == 0 else None)
        for xx, vv in zip([j - wd / 2, j + wd / 2], r):
            ax.text(xx, vv + .02, "%.2f" % vv, ha="center", fontsize=9)
    ax.axhline(1, ls="--", c="k", lw=1)
    ax.set_xticks(range(3)); ax.set_xticklabels(["%d–%d" % s_ for s_ in segs])
    ax.set_xlabel("距深端 (km)"); ax.set_ylabel("预测/真值 M2 振幅比")
    ax.set_title("衰减是外推造成，还是训练没学？")
    ax.set_ylim(0, 1.35); ax.grid(alpha=.3, axis="y"); ax.legend(fontsize=9)

    plt.suptitle("%s 垂向振幅剖面（%s）" % (args.case, args.npz), fontsize=12.5, y=1.02)
    o = os.path.join(PROJ, "results", "vertical_profile_%s.png" % args.case)
    plt.savefig(o, dpi=135, bbox_inches="tight")
    print("\n已写", o)


if __name__ == "__main__":
    main()
