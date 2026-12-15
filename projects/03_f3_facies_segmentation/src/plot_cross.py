"""跨方向零样本图：inline 训练 -> crossline 推理。"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
plt.rcParams["font.sans-serif"] = ["PingFang HK", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

import torch
from dataset import load_tensor, robust_norm
from model import ResNetUNet
from evaluate import predict_full

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
CMAP = ListedColormap(["#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F",
                       "#EDC948", "#B07AA1", "#FF9DA7", "#9C755F", "#BAB0AC"])


def main():
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    m = ResNetUNet(pretrained=False)
    m.load_state_dict(torch.load(os.path.join(RES, "ckpt_resnet_block.pt"), map_location="cpu"))
    m.to(dev).eval()

    n = 500
    t, msk = load_tensor("crossline", n, 1)
    pred = predict_full(m, t, dev).argmax(0)
    acc = (pred == msk).mean()

    d = json.load(open(os.path.join(RES, "eval_resnet_cross_step2.json")))
    ib = json.load(open(os.path.join(RES, "eval_resnet_test_block.json")))

    fig = plt.figure(figsize=(15, 4.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.15])

    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(robust_norm(t[0]), cmap="seismic", aspect="auto", vmin=-1, vmax=1)
    ax.set_title("crossline_500 amplitude\n(unseen direction)", fontsize=10)
    ax.set_xlabel("inline index"); ax.set_ylabel("time / depth")

    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(msk, cmap=CMAP, vmin=0, vmax=9, aspect="auto", interpolation="nearest")
    ax.set_title("manual interpretation\n(10 facies)", fontsize=10)
    ax.set_xlabel("inline index")

    ax = fig.add_subplot(gs[0, 2])
    ax.imshow(pred, cmap=CMAP, vmin=0, vmax=9, aspect="auto", interpolation="nearest")
    ax.set_title(f"prediction (trained on inline only)\npixel acc = {acc:.3f}", fontsize=10)
    ax.set_xlabel("inline index")

    ax = fig.add_subplot(gs[0, 3])
    labels = ["ResNet\ninline test\n(block split)", "ResNet\ncrossline\nzero-shot",
              "depth table\ncrossline"]
    vals = [ib["miou"], d["miou"], 0.6165]
    col = ["#2ca02c", "#17becf", "#9e9e9e"]
    b = ax.bar(range(3), vals, color=col, width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(range(3)); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 1.05); ax.set_ylabel("mIoU (10 facies)")
    ax.set_title("no direction-specific texture learned", fontsize=10)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out = os.path.join(RES, "03_跨方向零样本.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("saved", out, "| crossline_500 acc", round(float(acc), 4))


if __name__ == "__main__":
    main()
