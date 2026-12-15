# -*- coding: utf-8 -*-
"""171_compare_improve.py —— 三个改进方案的统一口径对比。

要小心的坑
----------
`--xmin 30` 直接把评估域从 3248 格点缩到 2752，R² 分母的方差跟着变，
所以 0.710 不能和 0.777 直接比。必须把基线也裁到同一域再算。

同时真正关心的是「中段弱信号区有没有安静下来」，所以除了 R²，
还要看沿断面 M2 幅值和分段误差。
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

RUNS = [
    ("基线", "multi_lstm_r09_dmd_h6_x.npz", "k"),
    ("屏蔽 x<30km", "multi_lstm_r09_dmd_h6_x_x30.npz", "tab:orange"),
    ("能量加权 α=0.5", "multi_lstm_r09_dmd_h6_x_w0.5.npz", "tab:red"),
]


def r2(p, q):
    return 1 - ((p - q) ** 2).sum() / ((q - q.mean()) ** 2).sum()


def m2_amp(u, t):
    om = 2 * np.pi / (12.42 / 24)
    X = np.stack([np.cos(om * t), np.sin(om * t)], 1)
    B = np.linalg.lstsq(X, u.reshape(len(t), -1), rcond=None)[0]
    return np.hypot(B[0], B[1]).reshape(u.shape[1], u.shape[2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="r09")
    ap.add_argument("--xmin", type=float, default=30.0, help="统一比较域")
    args = ap.parse_args()

    d = np.load(os.path.join(ML, RUNS[0][1]))
    xk_full = d["x_km"]
    k, T = int(d["k"]), d["true"].shape[0]
    s = np.load(os.path.join(ML, "schism_2dv_%s.npz" % args.case))
    t_full = s["t"][int(d["warm"]):][:T]

    data = []
    for name, f, c in RUNS:
        z = np.load(os.path.join(ML, f))
        xk = z["x_km"]
        ix = np.where(xk >= args.xmin)[0]
        data.append(dict(name=name, color=c, xk=xk[ix], ix=ix,
                         true=z["true"][:, ix], fr=z["fr"][:, ix], t=t_full,
                         k=int(z["k"]), T=z["true"].shape[0]))

    # ---- 同域 R² ----
    print("统一域 x >= %.0f km（%d 个断面位置）" % (args.xmin, len(data[0]["ix"])))
    print("%-16s %9s %9s %9s" % ("方案", "R2(free)", "相关", "相对误差"))
    res = []
    for d_ in data:
        kk = d_["k"]
        p, q = d_["fr"][kk:], d_["true"][kk:]
        r = r2(p.ravel(), q.ravel())
        cor = np.corrcoef(p.ravel(), q.ravel())[0, 1]
        rel = np.sqrt(((p - q) ** 2).mean()) / np.sqrt((q ** 2).mean())
        print("%-16s %9.3f %9.3f %9.3f" % (d_["name"], r, cor, rel))
        res.append((r, cor, rel))

    # ---- 分段误差（重点看中段）----
    print("\n分段相对误差：")
    segs = [(0, 20), (20, 50), (50, 100), (100, 150), (150, 250)]
    hdr = "%-16s" % "方案" + "".join("%12s" % ("%d–%d km" % s_) for s_ in segs)
    print(hdr)
    seg_res = []
    for d_ in data:
        kk = d_["k"]
        row = []
        for a, b in segs:
            ix = np.where((d_["xk"] >= a) & (d_["xk"] < b))[0]
            if len(ix) == 0:
                row.append(np.nan); continue
            p = d_["fr"][kk:][:, ix]; q = d_["true"][kk:][:, ix]
            row.append(np.sqrt(((p - q) ** 2).mean()) / (np.sqrt((q ** 2).mean()) + 1e-12))
        seg_res.append(row)
        print("%-16s" % d_["name"] + "".join("%12.3f" % v for v in row))

    # ---- 中段 M2 幅值 ----
    print("\n中段 (50–150 km) M2 振幅：")
    for d_ in data:
        kk = d_["k"]
        ix = np.where((d_["xk"] >= 50) & (d_["xk"] <= 150))[0]
        at = m2_amp(d_["true"][kk:][:, ix], d_["t"][kk:])
        af = m2_amp(d_["fr"][kk:][:, ix], d_["t"][kk:])
        print("  %-16s 真值 %.3f  预测 %.3f  (比值 %.2f)"
              % (d_["name"], at.mean(), af.mean(), af.mean() / (at.mean() + 1e-12)))

    # ---- 图 ----
    fig = plt.figure(figsize=(15.5, 8.4))
    gs = fig.add_gridspec(2, 2, hspace=.32, wspace=.24)

    ax = fig.add_subplot(gs[0, 0])
    names = [d_["name"] for d_ in data]
    ax.bar(range(len(names)), [r[0] for r in res], color=[d_["color"] for d_ in data])
    for i, r in enumerate(res):
        ax.text(i, r[0] + .008, "%.3f" % r[0], ha="center", fontsize=10.5)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=9, rotation=12)
    ax.set_ylabel("R² (free)"); ax.set_title("同域 R²（x ≥ %.0f km）" % args.xmin)
    ax.grid(alpha=.3, axis="y"); ax.set_ylim(min(r[0] for r in res) * .9, 1)

    ax = fig.add_subplot(gs[0, 1])
    for d_ in data:
        kk = d_["k"]
        cc = np.array([np.corrcoef(d_["fr"][i].ravel(), d_["true"][i].ravel())[0, 1]
                       for i in range(kk, d_["T"])])
        ax.plot(d_["t"][kk:], np.clip(cc, 0, 1), color=d_["color"], lw=1.6, label=d_["name"])
    ax.axhline(.8, ls=":", c="gray"); ax.axhline(.9, ls="--", c="silver")
    ax.set_xlabel("时间 (天)"); ax.set_ylabel("空间相关"); ax.set_ylim(0, 1)
    ax.set_title("空间结构随预报时长"); ax.legend(fontsize=9); ax.grid(alpha=.3)

    ax = fig.add_subplot(gs[1, 0])
    seg_names = ["%d–%d" % s_ for s_ in segs]
    wd = .26
    for j, (d_, row) in enumerate(zip(data, seg_res)):
        ax.bar(np.arange(len(segs)) + (j - 1) * wd, row, wd, color=d_["color"], label=d_["name"])
    ax.set_xticks(np.arange(len(segs))); ax.set_xticklabels(seg_names, fontsize=9)
    ax.set_xlabel("距深端 (km)"); ax.set_ylabel("分段相对误差")
    ax.set_title("误差沿断面（中段是重点）"); ax.legend(fontsize=9); ax.grid(alpha=.3, axis="y")

    ax = fig.add_subplot(gs[1, 1])
    iz = data[0]["true"].shape[2] // 2
    for d_ in data:
        kk = d_["k"]
        ax.plot(d_["xk"], m2_amp(d_["true"][kk:], d_["t"][kk:])[:, iz],
                color=d_["color"], lw=2.2, alpha=.55,
                label="%s（真值）" % d_["name"] if d_ is data[0] else None)
    ax.plot(data[0]["xk"], m2_amp(data[0]["true"][data[0]["k"]:], data[0]["t"][data[0]["k"]:])[:, iz],
            "k-", lw=2.6, label="SCHISM 真值")
    for d_ in data[1:]:
        kk = d_["k"]
        ax.plot(d_["xk"], m2_amp(d_["fr"][kk:], d_["t"][kk:])[:, iz],
                color=d_["color"], lw=1.4, ls="--", label="%s 预测" % d_["name"])
    ax.set_xlabel("距深端 (km)"); ax.set_ylabel("M2 振幅 (m/s)")
    ax.set_title("沿断面 M2 幅值（中层）"); ax.legend(fontsize=8); ax.grid(alpha=.3)

    plt.suptitle("r09 三方案同域对比（骨架=DMD、h=6、30ep、含绝对深度）", fontsize=12.5, y=.97)
    o = os.path.join(PROJ, "results", "improve_compare_%s.png" % args.case)
    plt.savefig(o, dpi=135, bbox_inches="tight")
    print("\n已写", o)


if __name__ == "__main__":
    main()
