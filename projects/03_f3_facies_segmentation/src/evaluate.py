"""
评估：滑动窗口推理整幅图像 → 逐类 IoU / 混淆矩阵 / 定性对比图。

用法：
    python evaluate.py --model resnet --split test
    python evaluate.py --depth-baseline          # 顺便把深度基线画进同一张图
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import load_tensor, split_ids
from model import ResNetUNet, SmallUNet

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
N_CLASS = 10
PATCH = 224
STRIDE = 112


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def win_starts(h, patch, stride):
    s = list(range(0, max(h - patch, 0) + 1, stride))
    if s[-1] + patch < h:
        s.append(h - patch)
    return s


@torch.no_grad()
def predict_full(model, t, device, batch=8):
    """滑动窗口 + 重叠区 logits 平均。t 形状 (C,H,W)，已归一化。"""
    h, w = t.shape[1:]
    logits = np.zeros((N_CLASS, h, w), dtype=np.float32)
    wsum = np.zeros((h, w), dtype=np.float32)
    buf, pos = [], []

    def flush():
        if not buf:
            return
        x = torch.from_numpy(np.stack(buf)).to(device)
        o = torch.softmax(model(x), 1).cpu().numpy()
        for k, (r, c) in enumerate(pos):
            logits[:, r:r + PATCH, c:c + PATCH] += o[k]
            wsum[r:r + PATCH, c:c + PATCH] += 1
        buf.clear(); pos.clear()

    for r in win_starts(h, PATCH, STRIDE):
        for c in win_starts(w, PATCH, STRIDE):
            buf.append(t[:, r:r + PATCH, c:c + PATCH])
            pos.append((r, c))
            if len(buf) >= batch:
                flush()
    flush()
    return logits / np.maximum(wsum, 1)


def confusion(pred, true):
    idx = true.ravel() * N_CLASS + pred.ravel()
    return np.bincount(idx, minlength=N_CLASS ** 2).reshape(N_CLASS, N_CLASS)


def iou_of(cm):
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    den = tp + fp + fn
    return np.where(den > 0, tp / np.maximum(den, 1), np.nan)


def boundary_band(mask, k=5):
    """层位边界两侧 ±k 像元的带状区域，单独统计——地貌/层序的价值主要在这条带上。"""
    e = np.zeros_like(mask, dtype=bool)
    e[1:] |= mask[1:] != mask[:-1]
    e[:-1] |= mask[1:] != mask[:-1]
    from scipy.ndimage import binary_dilation
    return binary_dilation(e, iterations=k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet", choices=["small", "resnet"])
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--max-imgs", type=int, default=0, help="0 表示全部")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--split-mode", default="block", choices=["block", "random"])
    ap.add_argument("--in-ch", type=int, default=1, choices=[1, 3])
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    device = get_device()
    sp = split_ids("inline", mode=args.split_mode)
    ids = sp[args.split]
    if args.max_imgs:
        ids = ids[: args.max_imgs]
    print(f"{args.split}: {len(ids)} 张 inline, device={device}")

    model = (SmallUNet(in_ch=args.in_ch) if args.model == "small"
             else ResNetUNet(pretrained=False))
    ckpt = args.ckpt or os.path.join(
        RES, f"ckpt_{args.model}{args.tag}_{args.split_mode}.pt")
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.to(device).eval()
    print(f"载入 {ckpt}")

    depth_tab = None
    p_tab = os.path.join(RES, "depth_table.npy")
    if os.path.exists(p_tab):
        depth_tab = np.load(p_tab)

    cm_model = np.zeros((N_CLASS, N_CLASS), dtype=np.int64)
    cm_depth = np.zeros((N_CLASS, N_CLASS), dtype=np.int64)
    cm_bnd = np.zeros((N_CLASS, N_CLASS), dtype=np.int64)
    cm_in = np.zeros((N_CLASS, N_CLASS), dtype=np.int64)

    samples = []
    for i, n in enumerate(ids):
        t, msk = load_tensor("inline", n, args.in_ch)
        prob = predict_full(model, t, device)
        pred = prob.argmax(0)

        cm_model += confusion(pred, msk)

        if depth_tab is not None:
            pdp = np.broadcast_to(depth_tab[: msk.shape[0]][:, None], msk.shape)
            cm_depth += confusion(pdp, msk)

        band = boundary_band(msk, 5)
        cm_bnd += confusion(pred[band], msk[band])
        cm_in += confusion(pred[~band], msk[~band])

        if len(samples) < 3 and i % max(len(ids) // 6, 1) == 0:
            samples.append((n, t[0], msk, pred))
        print(f"  [{i+1}/{len(ids)}] inline_{n} "
              f"acc={(pred == msk).mean():.3f}", flush=True)

    iou_m = iou_of(cm_model)
    acc_m = np.trace(cm_model) / cm_model.sum()
    res = {"model": args.model, "split": args.split, "n_img": len(ids),
           "pixel_acc": float(acc_m), "miou": float(np.nanmean(iou_m)),
           "iou": [None if np.isnan(v) else float(v) for v in iou_m],
           "boundary_miou": float(np.nanmean(iou_of(cm_bnd))),
           "interior_miou": float(np.nanmean(iou_of(cm_in)))}

    print(f"\n=== {args.model} / {args.split} ===")
    print(f"像素准确率 {acc_m:.4f}  mIoU {res['miou']:.4f}")
    print(f"边界带(±5px) mIoU {res['boundary_miou']:.4f}   内部 mIoU {res['interior_miou']:.4f}")
    for k in range(N_CLASS):
        print(f"  facies {k}: IoU {iou_m[k]:.4f}")

    if depth_tab is not None:
        acc_d = np.trace(cm_depth) / cm_depth.sum()
        m_d = np.nanmean(iou_of(cm_depth))
        res["depth_baseline"] = {"pixel_acc": float(acc_d), "miou": float(m_d)}
        res["gain_over_depth"] = float(res["miou"] - m_d)
        print(f"\n深度查表基线: acc {acc_d:.4f}  mIoU {m_d:.4f}")
        print(f"模型超出基线: {res['gain_over_depth']:+.4f} mIoU")

    # ---------- 图 ----------
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1])

    ax = fig.add_subplot(gs[0, :2])
    cmn = cm_model / np.maximum(cm_model.sum(1, keepdims=True), 1)
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"Confusion matrix (row-normalised) — mIoU {res['miou']:.3f}")
    ax.set_xticks(range(N_CLASS));  ax.set_yticks(range(N_CLASS))
    for k in range(N_CLASS):
        ax.text(k, k, f"{cmn[k,k]:.2f}", ha="center", va="center",
                fontsize=7, color="white" if cmn[k, k] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.03)

    ax = fig.add_subplot(gs[0, 2])
    x = np.arange(N_CLASS)
    ax.bar(x - 0.2, np.nan_to_num(iou_m), 0.4, label="model")
    if depth_tab is not None:
        ax.bar(x + 0.2, np.nan_to_num(iou_of(cm_depth)), 0.4, label="depth-only")
    ax.set_xticks(x); ax.set_ylim(0, 1); ax.legend(fontsize=8)
    ax.set_title("Per-class IoU"); ax.set_xlabel("facies")

    ax = fig.add_subplot(gs[0, 3])
    ax.axis("off")
    txt = [
        f"model          mIoU {res['miou']:.3f}",
        f"pixel acc      {res['pixel_acc']:.3f}",
        f"boundary ±5px  {res['boundary_miou']:.3f}",
        f"interior       {res['interior_miou']:.3f}",
    ]
    if depth_tab is not None:
        txt += [f"depth-only     {res['depth_baseline']['miou']:.3f}",
                f"gain           {res['gain_over_depth']:+.3f}"]
    ax.text(0.02, 0.95, "\n".join(txt), va="top", family="monospace", fontsize=10)

    if samples:
        n, img, msk, pred = samples[0]
        ax = fig.add_subplot(gs[1, 0])
        ax.imshow(img, cmap="gray", aspect="auto",
                  vmin=np.percentile(img, 1), vmax=np.percentile(img, 99))
        ax.set_title(f"seismic inline_{n}", fontsize=9); ax.axis("off")
        ax = fig.add_subplot(gs[1, 1])
        ax.imshow(msk, cmap="tab10", vmin=-0.5, vmax=9.5, aspect="auto")
        ax.set_title("label", fontsize=9); ax.axis("off")
        ax = fig.add_subplot(gs[1, 2])
        ax.imshow(pred, cmap="tab10", vmin=-0.5, vmax=9.5, aspect="auto")
        ax.set_title("prediction", fontsize=9); ax.axis("off")
        ax = fig.add_subplot(gs[1, 3])
        ax.imshow((pred != msk), cmap="Reds", aspect="auto", vmin=0, vmax=1)
        ax.set_title(f"error ({(pred!=msk).mean():.1%})", fontsize=9); ax.axis("off")

    fig.suptitle(f"Seismic facies segmentation — {args.model} / {args.split}", fontsize=13)
    fig.tight_layout()
    out = os.path.join(RES, f"eval_{args.model}{args.tag}_{args.split}_{args.split_mode}.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"图已保存 {out}")

    with open(os.path.join(RES, f"eval_{args.model}{args.tag}_{args.split}_{args.split_mode}.json"), "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    np.save(os.path.join(RES, f"cm_{args.model}{args.tag}_{args.split}_{args.split_mode}.npy"), cm_model)
    print("指标已保存")


if __name__ == "__main__":
    main()
