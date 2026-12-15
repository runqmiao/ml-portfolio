"""汇总图：把四个设置放在同一张图上，这是整个项目最该被记住的一张。"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def j(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return None
    return json.load(open(p))


def main():
    rows = []
    d = j("baseline_depth.json")
    if d:
        rows.append(("Depth lookup only\n(no image)", d[1]["miou"], "#9e9e9e"))
    r = j("eval_small_test_random.json")
    if r:
        rows.append(("Random split\n(test amid training blocks)", r["miou"], "#d62728"))
    v = j("eval_small_val_block.json")
    if v:
        rows.append(("Block split · interpolation\n(held-out gap block)", v["miou"], "#ff7f0e"))
    t = j("eval_small_test_block.json")
    if t:
        rows.append(("Block split · extrapolation\n(separate 131-inline block)", t["miou"], "#1f77b4"))
    rs = j("eval_resnet_test_block.json")
    if rs:
        rows.append(("ResNet18 encoder\n(extrapolation, same block)", rs["miou"], "#2ca02c"))
    ic = j("eval_small3ch_test_block.json")
    if ic:
        rows.append(("+ instantaneous attributes\n(3-ch input, same block)", ic["miou"], "#8c564b"))
    cr = j("eval_resnet_cross_920-1249.json")
    if cr:
        rows.append(("Crossline block \u00b7 zero-shot\n(train inline only)", cr["miou"], "#17becf"))
    cj = j("eval_resnetjoint_cross_920-1249.json")
    if cj:
        rows.append(("Crossline block \u00b7 joint training\n(inline + crossline)", cj["miou"], "#7f2fd6"))

    fig, ax = plt.subplots(figsize=(10, 5.2))
    y = np.arange(len(rows))[::-1]
    vals = [r[1] for r in rows]
    ax.barh(y, vals, color=[r[2] for r in rows], height=0.62)
    for yy, v_ in zip(y, vals):
        ax.text(v_ + 0.012, yy, f"{v_:.3f}", va="center", fontsize=11, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.5)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel(f"mIoU on 10 facies   (dashed line = depth-only {rows[0][1]:.3f})")
    ax.axvline(rows[0][1], ls="--", lw=1, color="#9e9e9e")

    ax.set_title("Same network, same data — the number depends on how you split", fontsize=12)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    out = os.path.join(RES, "02_对照总表.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("saved", out)
    for r_ in rows:
        print(f"  {r_[0].replace(chr(10),' '):55s} {r_[1]:.4f}")


if __name__ == "__main__":
    main()
