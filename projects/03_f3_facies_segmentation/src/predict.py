"""
单图/批量推理与可视化。

用法：
    python predict.py --inline 620
    python predict.py --inline 620 --model resnet --out results/pred_620.png
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import load_tensor
from evaluate import get_device, predict_full
from model import ResNetUNet, SmallUNet

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def draw(num, model, device, out, depth_tab=None, in_ch=1):
    t, msk = load_tensor("inline", num, in_ch)
    img = t[0]
    prob = predict_full(model, t, device)
    pred = prob.argmax(0)
    conf = prob.max(0)

    n_panel = 5 if depth_tab is not None else 4
    fig, axes = plt.subplots(1, n_panel, figsize=(4.2 * n_panel, 4.6))

    axes[0].imshow(img, cmap="gray", aspect="auto",
                   vmin=np.percentile(img, 1), vmax=np.percentile(img, 99))
    axes[0].set_title("Seismic amplitude")

    axes[1].imshow(msk, cmap="tab10", vmin=-0.5, vmax=9.5, aspect="auto")
    axes[1].set_title("Interpretation (label)")

    axes[2].imshow(pred, cmap="tab10", vmin=-0.5, vmax=9.5, aspect="auto")
    axes[2].set_title(f"Prediction  acc={np.mean(pred == msk):.3f}")

    axes[3].imshow(pred != msk, cmap="Reds", aspect="auto", vmin=0, vmax=1)
    axes[3].set_title(f"Error  ({np.mean(pred != msk):.1%} pixels)")

    if depth_tab is not None:
        dp = np.broadcast_to(depth_tab[: msk.shape[0]][:, None], msk.shape)
        axes[4].imshow(dp, cmap="tab10", vmin=-0.5, vmax=9.5, aspect="auto")
        axes[4].set_title(f"Depth-only baseline  acc={np.mean(dp == msk):.3f}")

    for a in axes:
        a.set_xlabel("crossline"); a.set_ylabel("time sample")
    fig.suptitle(f"inline_{num}", fontsize=13)
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}  acc={np.mean(pred == msk):.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inline", type=int, default=620)
    ap.add_argument("--model", default="resnet", choices=["small", "resnet"])
    ap.add_argument("--out", default="")
    ap.add_argument("--split-mode", default="block")
    ap.add_argument("--in-ch", type=int, default=1, choices=[1, 3])
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    device = get_device()
    m = (SmallUNet(in_ch=args.in_ch) if args.model == "small"
         else ResNetUNet(pretrained=False))
    m.load_state_dict(torch.load(os.path.join(RES, f"ckpt_{args.model}{args.tag}_{args.split_mode}.pt"),
                                 map_location="cpu"))
    m.to(device).eval()

    tab_p = os.path.join(RES, "depth_table.npy")
    tab = np.load(tab_p) if os.path.exists(tab_p) else None

    out = args.out or os.path.join(RES, f"pred_{args.inline}.png")
    draw(args.inline, m, device, out, tab, args.in_ch)


if __name__ == "__main__":
    main()
