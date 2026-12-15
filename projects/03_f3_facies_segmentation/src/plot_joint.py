"""联合训练对比图：同一张 held-out crossline，零样本 vs 联合训练。"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
plt.rcParams["font.sans-serif"] = ["PingFang HK", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from dataset import load_tensor, robust_norm
from model import ResNetUNet
from evaluate import predict_full

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
CMAP = ListedColormap(["#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F",
                       "#EDC948", "#B07AA1", "#FF9DA7", "#9C755F", "#BAB0AC"])


def load(name):
    m = ResNetUNet(pretrained=False)
    m.load_state_dict(torch.load(os.path.join(RES, name), map_location="cpu"))
    return m


def main():
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    m0 = load("ckpt_resnet_block.pt").to(dev).eval()
    m1 = load("ckpt_resnet_joint.pt").to(dev).eval()

    n = 1100
    t, msk = load_tensor("crossline", n, 1)
    p0 = predict_full(m0, t, dev).argmax(0)
    p1 = predict_full(m1, t, dev).argmax(0)
    a0, a1 = (p0 == msk).mean(), (p1 == msk).mean()

    z = json.load(open(os.path.join(RES, "eval_resnet_cross_920-1249.json")))
    j = json.load(open(os.path.join(RES, "eval_resnetjoint_cross_920-1249.json")))

    fig = plt.figure(figsize=(16, 4.8))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 1.25])

    for k, (arr, title) in enumerate([
            (robust_norm(t[0]), f"crossline_{n} amplitude"),
            (msk, "manual interpretation")]):
        ax = fig.add_subplot(gs[0, k])
        if k == 0:
            ax.imshow(arr, cmap="seismic", aspect="auto", vmin=-1, vmax=1)
        else:
            ax.imshow(arr, cmap=CMAP, vmin=0, vmax=9, aspect="auto", interpolation="nearest")
        ax.set_title(title, fontsize=10); ax.set_xlabel("inline index")

    for k, (arr, title) in enumerate([
            (p0, f"zero-shot (inline only)\nacc = {a0:.3f}"),
            (p1, f"joint training\nacc = {a1:.3f}")], start=2):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(arr, cmap=CMAP, vmin=0, vmax=9, aspect="auto", interpolation="nearest")
        ax.set_title(title, fontsize=10); ax.set_xlabel("inline index")

    ax = fig.add_subplot(gs[0, 4])
    x = np.arange(10)
    ax.bar(x - 0.2, z["per_class_iou"], 0.4, label=f"zero-shot ({z['miou']:.3f})", color="#17becf")
    ax.bar(x + 0.2, j["per_class_iou"], 0.4, label=f"joint ({j['miou']:.3f})", color="#7f2fd6")
    ax.set_xticks(x); ax.set_xlabel("facies class"); ax.set_ylabel("IoU")
    ax.set_ylim(0, 1.05); ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")
    ax.set_title("per-class IoU on crossline block 920-1249", fontsize=9.5)

    fig.tight_layout()
    out = os.path.join(RES, "04_联合训练对比.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("saved", out, f"| crossline_{n}: zero {a0:.4f} joint {a1:.4f}")


if __name__ == "__main__":
    main()
