"""152_plot_freerun.py —— 自由运行结果图

四面板：
  1. 逐帧相对误差：teacher forcing vs 自由运行
  2. 逐帧相关：同上
  3. 两个时刻的垂向剖面（起点 vs 末端）
  4. x–t 误差图

用法：python 152_plot_freerun.py --case r09
"""
import os, sys, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="r09")
    args = ap.parse_args()

    f = os.path.join(PROJ, "data", "ml", "freerun_%s.npz" % args.case)
    d = np.load(f)
    true, tf, fr = d["true"], d["tf"], d["fr"]
    rel_tf, rel_fr = d["rel_tf"], d["rel_fr"]
    cor_tf, cor_fr = d["cor_tf"], d["cor_fr"]
    k, dz = int(d["k"]), int(d["dz"])
    x, H, dep = d["x"], d["H"], d["dep"]

    T, nx, nzs = true.shape
    t = np.arange(T) * 1.5 / 24.0   # 天

    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, 3, hspace=0.32, wspace=0.28)

    # 1. 相对误差随帧
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(t[k:], rel_tf, lw=1.4, color="#2a9d8f", label="teacher forcing")
    ax.plot(t[k:], rel_fr, lw=1.4, color="#e76f51", label="自由运行")
    ax.set_xlabel("时间 (天)"); ax.set_ylabel("相对误差")
    ax.set_title("逐帧相对误差")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # 2. 相关
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(t[k:], cor_tf, lw=1.4, color="#2a9d8f", label="teacher forcing")
    ax.plot(t[k:], cor_fr, lw=1.4, color="#e76f51", label="自由运行")
    ax.axhline(0.9, ls="--", lw=0.8, color="gray")
    ax.set_xlabel("时间 (天)"); ax.set_ylabel("空间相关")
    ax.set_title("逐帧空间相关")
    ax.set_ylim(0, 1.05); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # 3. 误差随时间的均值（分 x 段）
    ax = fig.add_subplot(gs[0, 2])
    segs = [(0, 50), (50, 100), (100, 150), (150, nx)]
    names = ["0–50", "50–100", "100–150", "150–202"]
    for (a, b), nm in zip(segs, names):
        e = np.abs(fr[k:, a:b] - true[k:, a:b]).mean(axis=(1, 2))
        ax.plot(t[k:], e, lw=1.2, label="%s km" % nm)
    ax.set_xlabel("时间 (天)"); ax.set_ylabel("平均绝对误差")
    ax.set_title("分段误差随时间")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    # 4. 起点剖面
    ax = fig.add_subplot(gs[1, 0])
    i = min(k + 2, T - 1)
    col = nx // 4
    zz = dep[col]
    ax.plot(zz, true[i, col], "k-", lw=2, label="SCHISM")
    ax.plot(zz, fr[i, col], "--", color="#e76f51", lw=1.6, label="自由运行")
    ax.invert_yaxis()
    ax.set_xlabel("|u| (归一化)"); ax.set_ylabel("z/H")
    ax.set_title("第 %d 帧 · x=%d km" % (i, int(x[col])))
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # 5. 末端剖面
    ax = fig.add_subplot(gs[1, 1])
    i = T - 1
    ax.plot(zz, true[i, col], "k-", lw=2, label="SCHISM")
    ax.plot(zz, fr[i, col], "--", color="#e76f51", lw=1.6, label="自由运行")
    ax.invert_yaxis()
    ax.set_xlabel("|u| (归一化)"); ax.set_ylabel("z/H")
    ax.set_title("第 %d 帧 · x=%d km" % (i, int(x[col])))
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # 6. x–t 误差
    ax = fig.add_subplot(gs[1, 2])
    err = np.abs(fr[k:] - true[k:]).mean(axis=2)   # (T-k, nx)
    im = ax.pcolormesh(x, t[k:], err, shading="auto", cmap="magma")
    ax.set_xlabel("x (km)"); ax.set_ylabel("时间 (天)")
    ax.set_title("自由运行误差 (x–t)")
    plt.colorbar(im, ax=ax, label="|Δu|")

    fig.suptitle("LSTM 自由运行：误差累积与相位漂移（%s 留出）" % args.case, fontsize=13)
    out = os.path.join(PROJ, "results", "freerun_%s.png" % args.case)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("已写 %s" % out)


if __name__ == "__main__":
    main()
