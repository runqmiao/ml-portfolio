"""
训练脚本。

用法：
    python train.py --model small --epochs 30
    python train.py --model resnet --epochs 30 --batch 8

产物：
    results/ckpt_<model>.pt          最佳权重
    results/history_<model>.json     训练曲线数据
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import PatchDataset, class_counts, split_ids
from model import ComboLoss, ResNetUNet, SmallUNet

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)

N_CLASS = 10


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def quick_val(model, loader, device):
    """验证集上累计混淆矩阵，算 mIoU。"""
    model.eval()
    cm = np.zeros((N_CLASS, N_CLASS), dtype=np.int64)
    for x, y, *_ in loader:
        x = x.to(device)
        p = model(x).argmax(1).cpu().numpy()
        y = y.numpy()
        idx = y.ravel() * N_CLASS + p.ravel()
        cm += np.bincount(idx, minlength=N_CLASS ** 2).reshape(N_CLASS, N_CLASS)
    return cm


def miou_from_cm(cm):
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    denom = tp + fp + fn
    iou = np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)
    return np.nanmean(iou), iou


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="small", choices=["small", "resnet"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--patch", type=int, default=224)
    ap.add_argument("--ppi", type=int, default=4, help="每张图每轮采样 patch 数")
    ap.add_argument("--val-imgs", type=int, default=12, help="验证用几张图（滑动窗口较慢）")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--steps-per-epoch", type=int, default=0, help="0 表示用全部")
    ap.add_argument("--split", default="block", choices=["block", "random"])
    ap.add_argument("--in-ch", type=int, default=1, choices=[1, 3])
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    device = get_device()
    print(f"device = {device}")

    sp = split_ids("inline", mode=args.split)
    print({k: len(v) for k, v in sp.items()})

    tr = PatchDataset("inline", sp["train"], patch=args.patch, mode="train",
                      patches_per_image=args.ppi, augment=True, in_ch=args.in_ch)
    # 验证用规则窗口，只为算 mIoU，不需要全量，限制张数控制时间
    va = PatchDataset("inline", sp["val"][:args.val_imgs], patch=args.patch,
                      stride=args.patch, mode="eval", in_ch=args.in_ch)

    tr_loader = DataLoader(tr, batch_size=args.batch, shuffle=True,
                           num_workers=args.workers, drop_last=True,
                           persistent_workers=args.workers > 0)
    va_loader = DataLoader(va, batch_size=4, shuffle=False, num_workers=0)

    # 类别重加权：F3 各类较均衡，仍轻微加权压制极端类
    cnt = class_counts(sp["train"])
    freq = cnt / cnt.sum()
    w = 1.0 / np.power(freq + 1e-6, 0.3)
    w = w / w.mean()
    print("class freq:", np.round(freq, 3).tolist())
    print("class weight:", np.round(w, 2).tolist())

    model = (SmallUNet(in_ch=args.in_ch) if args.model == "small"
             else ResNetUNet(pretrained=True))
    model = model.to(device)
    crit = ComboLoss(w_ce=1.0, w_dice=1.0,
                     class_weight=torch.tensor(w, dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best = -1.0
    hist = {"train_loss": [], "val_miou": [], "val_iou": [], "epoch_time": []}

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        run = 0.0
        n = 0
        limit = args.steps_per_epoch or len(tr_loader)
        for it, (x, y) in enumerate(tr_loader):
            if it >= limit:
                break
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            run += loss.item()
            n += 1
            if (it + 1) % 50 == 0:
                print(f"  ep{ep} it{it+1}/{limit} loss={run/n:.4f}", flush=True)
        sched.step()

        cm = quick_val(model, va_loader, device)
        m, per = miou_from_cm(cm)
        acc = np.trace(cm) / cm.sum()
        dt = time.time() - t0
        print(f"[ep {ep:3d}] loss={run/max(n,1):.4f}  val_mIoU={m:.4f}  "
              f"val_acc={acc:.4f}  {dt:.0f}s", flush=True)

        hist["train_loss"].append(run / max(n, 1))
        hist["val_miou"].append(float(m))
        hist["val_iou"].append([float(v) if not np.isnan(v) else None for v in per])
        hist["epoch_time"].append(dt)

        if m > best:
            best = m
            torch.save(model.state_dict(), os.path.join(RES, f"ckpt_{args.model}{args.tag}_{args.split}.pt"))
            print(f"   * best -> {best:.4f}")

    hist["best_miou"] = best
    hist["args"] = vars(args)
    with open(os.path.join(RES, f"history_{args.model}{args.tag}_{args.split}.json"), "w") as f:
        json.dump(hist, f, indent=2, ensure_ascii=False)
    print(f"完成，best val mIoU = {best:.4f}")


if __name__ == "__main__":
    main()
