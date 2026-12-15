# -*- coding: utf-8 -*-
"""164_plot_skel_warm.py —— 骨架 × 数据口径 的四格对照。

四组数据来自 161_lstm_warm.py（test=r09，train=v1/v3/v4/v5，80 epochs）：
  celt + warm=0   基线（复刻 147 的口径）
  celt + warm=30  只改数据口径
  dmd  + warm=30  只改骨架（在已改口径的基础上）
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

CASES = [
    ("celt", 0,  "CELT + 不截断", "b", "-"),
    ("celt", 30, "CELT + 截断", "b", "--"),
    ("dmd", 30,  "DMD + 截断", "r", "-"),
]


def r2(p, q):
    return 1 - ((p - q) ** 2).sum() / ((q - q.mean()) ** 2).sum()


def main():
    ds = {}
    for sk, w, lab, c, ls in CASES:
        f = os.path.join(PROJ, "data", "ml", "warm_lstm_r09_%s_w%d.npz" % (sk, w))
        if not os.path.exists(f):
            print("缺", f); return
        ds[(sk, w)] = (np.load(f), lab, c, ls)
    d0 = ds[("celt", 0)][0]
    dt = 7.94 / 126

    fig = plt.figure(figsize=(17, 9.6))
    gs = fig.add_gridspec(2, 3, hspace=.33, wspace=.27)

    # (a) 相对误差随时间
    ax = fig.add_subplot(gs[0, 0])
    for key, (d, lab, c, ls) in ds.items():
        m = int(d["warm"])
        ax.plot((np.arange(len(d["rel_fr"])) + int(d["k"]) + m) * dt, d["rel_fr"],
                c=c, ls=ls, lw=1.6, label=lab)
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.set_xlabel("时间 (天)"); ax.set_ylabel("逐帧相对误差")
    ax.set_title("自由运行：相对误差"); ax.legend(fontsize=8.5); ax.grid(alpha=.3)
    ax.set_ylim(0, 1.3)

    # (b) 相关随时间
    ax = fig.add_subplot(gs[0, 1])
    for key, (d, lab, c, ls) in ds.items():
        m = int(d["warm"])
        ax.plot((np.arange(len(d["cor_fr"])) + int(d["k"]) + m) * dt, d["cor_fr"],
                c=c, ls=ls, lw=1.6, label=lab)
    ax.set_xlabel("时间 (天)"); ax.set_ylabel("逐帧空间相关")
    ax.set_title("自由运行：空间结构"); ax.legend(fontsize=8.5); ax.grid(alpha=.3)
    ax.set_ylim(0, 1)

    # (c) R2 柱状：teacher vs free
    ax = fig.add_subplot(gs[0, 2])
    xs = np.arange(len(ds)); w = .36
    tfv, frv, labs = [], [], []
    for key, (d, lab, c, ls) in ds.items():
        k = int(d["k"])
        tfv.append(r2(d["tf"][k:].ravel(), d["true"][k:].ravel()))
        frv.append(r2(d["fr"][k:].ravel(), d["true"][k:].ravel()))
        labs.append(lab)
    ax.bar(xs - w / 2, tfv, w, color="lightgray", edgecolor="k", lw=.6, label="teacher forcing")
    ax.bar(xs + w / 2, frv, w, color="steelblue", edgecolor="k", lw=.6, label="自由运行")
    for i in range(len(xs)):
        ax.text(xs[i] - w / 2, tfv[i] + .015, "%.3f" % tfv[i], ha="center", fontsize=8)
        ax.text(xs[i] + w / 2, frv[i] + .015, "%.3f" % frv[i], ha="center", fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels(labs, fontsize=8.5, rotation=12)
    ax.set_ylabel("R²"); ax.set_ylim(0, 1.12)
    ax.set_title("R²：单步 vs 自由运行"); ax.legend(fontsize=8.5)
    ax.grid(alpha=.3, axis="y")

    # (d) 骨架质量对比
    ax = fig.add_subplot(gs[1, 0])
    cel = np.load(os.path.join(PROJ, "data", "celt_py_r09.npz"))
    dmd = np.load(os.path.join(PROJ, "data", "dmd_skel_r09.npz"))
    s = np.load(os.path.join(PROJ, "data", "ml", "schism_2dv_r09.npz"))
    u = s["u"]; t = s["t"]
    om = 2 * np.pi / (12.42 / 24)
    Xm = np.stack([np.cos(om * t), np.sin(om * t)], 1)
    B = np.linalg.lstsq(Xm, u.reshape(len(t), -1), rcond=None)[0]
    A = np.hypot(B[0], B[1]).reshape(u.shape[1], u.shape[2])
    iz = A.shape[1] // 2
    x = s["x_km"]
    ax.plot(x, A[:, iz], "k-", lw=2, label="SCHISM 真值")
    ax.plot(x, dmd["amp"][:, iz], "r--", lw=1.5, label="DMD 骨架 r=%.3f" % dmd["cor"])
    uc = np.abs(cel["u"]); xu = cel["X_km"]; zu = cel["z_out"]
    Hc = cel["H_profile"]
    if Hc[0] < Hc[-1]:
        xu = xu[-1] + xu[0] - xu; uc = uc[:, ::-1]; Hc = Hc[::-1]
    dep = s["z"].mean(1) if "z" in s else None
    # 取中层：用归一化深度近似，取第 31 层
    ax.plot(xu, uc[:, min(30, uc.shape[1] - 1)], "b:", lw=1.5,
            label="CELT 骨架 r=0.073")
    ax.set_xlabel("距深端 (km)"); ax.set_ylabel("M2 振幅 (m/s)")
    ax.set_title("r09 中层：三种骨架的空间结构"); ax.legend(fontsize=8.5); ax.grid(alpha=.3)

    # (e) 中层断面平均时序（warm30 的两组）
    ax = fig.add_subplot(gs[1, 1])
    for key in [("celt", 30), ("dmd", 30)]:
        d, lab, c, ls = ds[key]
        iz2 = d["true"].shape[2] // 2
        m = int(d["warm"])
        tt = (np.arange(d["true"].shape[0]) + m) * dt
        ax.plot(tt, d["fr"][:, :, iz2].mean(1), c=c, ls=ls, lw=1.5, label="LSTM " + lab)
    m = int(d0["warm"])
    tt = (np.arange(d0["true"].shape[0]) + m) * dt
    ax.plot(tt, d0["fr"][:, :, d0["true"].shape[2] // 2].mean(1), "g-", lw=1.2, alpha=.7,
            label="LSTM CELT + 不截断")
    ax.plot(tt, d0["true"][:, :, d0["true"].shape[2] // 2].mean(1), "k-", lw=2.2, label="SCHISM")
    ax.set_xlabel("时间 (天)"); ax.set_ylabel("中层断面平均 u (m/s)")
    ax.set_title("自由运行时序"); ax.legend(fontsize=7.5); ax.grid(alpha=.3)

    # (f) 诊断：收益归因
    ax = fig.add_subplot(gs[1, 2])
    base = r2(d0["fr"][int(d0["k"]):].ravel(), d0["true"][int(d0["k"]):].ravel())
    d30 = ds[("celt", 30)][0]
    w30 = r2(d30["fr"][int(d30["k"]):].ravel(), d30["true"][int(d30["k"]):].ravel())
    dm = ds[("dmd", 30)][0]
    dmd30 = r2(dm["fr"][int(dm["k"]):].ravel(), dm["true"][int(dm["k"]):].ravel())
    ax.barh([2, 1, 0], [base, w30 - base, dmd30 - w30],
            color=["lightgray", "steelblue", "salmon"], edgecolor="k", lw=.6)
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels(["基线 (%.3f)" % base, "丢 spin-up (+%.3f)" % (w30 - base),
                        "换 DMD 骨架 (+%.3f)" % (dmd30 - w30)], fontsize=9)
    ax.set_xlabel("自由运行 R² 的变化")
    ax.set_title("收益归因：数据口径 vs 模型结构")
    ax.grid(alpha=.3, axis="x")
    ax.axvline(0, color="k", lw=1)

    plt.suptitle("R09 留出断面：骨架类型 × 数据口径（80 epochs，均同配置）", fontsize=13, y=.975)
    o = os.path.join(PROJ, "results", "skel_warm_grid.png")
    plt.savefig(o, dpi=135, bbox_inches="tight")
    print("已写", o)

    print("\n%-20s %10s %10s %10s %10s"
          % ("配置", "R²(tf)", "R²(free)", "相关(free)", "相对误差"))
    for key, (d, lab, c, ls) in ds.items():
        k = int(d["k"])
        print("%-20s %10.3f %10.3f %10.3f %10.3f"
              % (lab, r2(d["tf"][k:].ravel(), d["true"][k:].ravel()),
                 r2(d["fr"][k:].ravel(), d["true"][k:].ravel()),
                 d["cor_fr"].mean(), d["rel_fr"].mean()))


if __name__ == "__main__":
    main()
