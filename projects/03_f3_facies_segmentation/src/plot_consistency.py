"""正交一致性图：一致率随深度怎么变、分歧能不能当置信度、分歧长什么样。"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
plt.rcParams["font.sans-serif"] = ["PingFang HK", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from dataset import load_one, robust_norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def main():
    z = np.load(os.path.join(RES, "consist_preds_joint.npz"))
    ils, xls = z["il_ids"], z["xl_ids"]
    P_il, P_xl = z["p_il"], z["p_xl"]
    stat = json.load(open(os.path.join(RES, "consistency_joint.json")))

    cols = xls - 300
    il0 = int(np.argmin(np.abs(ils - 400)))
    il = int(ils[il0])
    A = P_il[il0][:, cols]
    B = np.stack([P_xl[k][:, il - 100] for k in range(len(xls))], axis=1)
    dis = A != B
    img, msk = load_one("inline", il)

    # 逐行（时间/深度）一致率
    row_agree = 1 - dis.mean(1)

    fig = plt.figure(figsize=(16, 4.8))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.5, 1.5, 0.55, 1.1])

    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(robust_norm(img)[:, cols], cmap="seismic", aspect="auto", vmin=-1, vmax=1)
    ax.set_title(f"inline_{il} amplitude (crossline {xls[0]}-{xls[-1]})", fontsize=10)
    ax.set_xlabel("crossline (every 5th)"); ax.set_ylabel("time / depth")

    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(np.where(dis, 1, np.nan), cmap="autumn", aspect="auto",
              interpolation="nearest", vmin=0, vmax=1)
    ax.set_title(f"where the two directions disagree\n{dis.mean()*100:.1f}% of voxels", fontsize=10)
    ax.set_xlabel("crossline (every 5th)")

    ax = fig.add_subplot(gs[0, 2])
    ax.plot(row_agree, np.arange(len(row_agree)), color="#1f77b4", lw=1.2)
    ax.set_ylim(len(row_agree), 0)
    ax.set_xlim(0.85, 1.005)
    ax.set_xlabel("agreement"); ax.set_ylabel("time / depth")
    ax.set_title("agreement vs depth", fontsize=10)
    ax.grid(alpha=0.25)

    ax = fig.add_subplot(gs[0, 3])
    share = stat["voxel_share_agree"]
    vals = [stat["acc_when_agree"], stat["acc_when_disagree"]]
    bars = ax.bar([0, 1], vals, color=["#2ca02c", "#d62728"], width=0.55)
    for b, v, s in zip(bars, vals, [share, 1 - share]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}\n({s*100:.1f}% 体素)",
                ha="center", fontsize=9)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["两侧一致", "两侧不一致"], fontsize=10)
    ax.set_ylim(0, 1.18); ax.set_ylabel("accuracy (vs inline labels)")
    ax.set_title("disagreement = free uncertainty", fontsize=10)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out = os.path.join(RES, "05_正交一致性.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("saved", out)
    print(f"inline_{il}: 分歧 {dis.mean()*100:.2f}% | 整体一致率 {stat['agreement']:.4f}")


if __name__ == "__main__":
    main()
