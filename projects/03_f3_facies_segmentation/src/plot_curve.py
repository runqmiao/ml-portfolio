"""把训练曲线和最终对照画成一张图。"""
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


def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    colors = {"block": "#1f77b4", "random": "#d62728"}

    for sp in ["block", "random"]:
        h = load(f"history_small_{sp}.json")
        if h is None:
            continue
        ep = np.arange(1, len(h["val_miou"]) + 1)
        axes[0].plot(ep, h["train_loss"], color=colors[sp], label=f"{sp} loss")
        axes[1].plot(ep, h["val_miou"], color=colors[sp],
                     label=f"{sp} val mIoU  (best {max(h['val_miou']):.3f})")

    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("train loss")
    axes[0].set_yscale("log"); axes[0].set_title("Training loss")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("val mIoU")
    axes[1].set_title("Validation mIoU")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    fig.suptitle("Block split vs random split (same model, same 581 inlines)")
    fig.tight_layout()
    out = os.path.join(RES, "01_训练曲线.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
