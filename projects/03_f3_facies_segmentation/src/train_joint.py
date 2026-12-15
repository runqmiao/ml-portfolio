"""双方向联合训练：inline + crossline 一起喂。

与单方向训练的差别只有一处——一个 batch 里同时有 inline 和 crossline 剖面，
模型必须同时适应两种方向的反射纹理，等价于把数据量翻倍。

模型选择用 crossline 的独立验证块（860–899），最终指标报 crossline 测试块（920–1249）；
inline 测试块在联合训练下不再是干净的held-out集（每条 crossline 都覆盖 inline 100–750），
所以**不报 inline 指标**，这一点在 README 里写明。

用法：
    python train_joint.py --model resnet --epochs 25
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import (JointPatchDataset, PatchDataset, class_counts_joint,
                     class_counts, cross_ids, split_ids)
from model import ComboLoss, ResNetUNet, SmallUNet
from train import get_device, miou_from_cm, quick_val

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
N_CLASS = 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet", choices=["small", "resnet"])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--patch", type=int, default=224)
    ap.add_argument("--ppi", type=int, default=4)
    ap.add_argument("--val-imgs", type=int, default=10)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--tag", default="joint")
    args = ap.parse_args()

    device = get_device()
    print(f"device = {device}")

    sp = split_ids("inline", mode="block")
    pairs = [("inline", n) for n in sp["train"]] + \
            [("crossline", n) for n in cross_ids("train")]
    print(f"inline {len(sp['train'])} + crossline {len(cross_ids('train'))} "
          f"= {len(pairs)} 张，每轮 {len(pairs) * args.ppi} 个 patch")

    tr = JointPatchDataset(pairs, patch=args.patch, patches_per_image=args.ppi,
                           augment=True, in_ch=1)
    va = PatchDataset("crossline", cross_ids("val")[:args.val_imgs], patch=args.patch,
                      stride=args.patch, mode="eval", in_ch=1)

    tr_loader = DataLoader(tr, batch_size=args.batch, shuffle=True,
                           num_workers=args.workers, drop_last=True)
    va_loader = DataLoader(va, batch_size=4, shuffle=False, num_workers=0)

    cnt = class_counts_joint(pairs)
    freq = cnt / cnt.sum()
    w = 1.0 / np.power(freq + 1e-6, 0.3)
    w = w / w.mean()
    print("class freq:", np.round(freq, 3).tolist())

    model = (ResNetUNet(pretrained=True) if args.model == "resnet"
             else SmallUNet(in_ch=1)).to(device)
    crit = ComboLoss(w_ce=1.0, w_dice=1.0,
                     class_weight=torch.tensor(w, dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best = -1.0
    hist = {"train_loss": [], "val_miou": [], "epoch_time": []}

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        run, n = 0.0, 0
        for it, (x, y) in enumerate(tr_loader):
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            run += loss.item(); n += 1
            if (it + 1) % 100 == 0:
                print(f"  ep{ep} it{it+1}/{len(tr_loader)} loss={run/n:.4f}", flush=True)
        sched.step()

        cm = quick_val(model, va_loader, device)
        m, _ = miou_from_cm(cm)
        acc = np.trace(cm) / cm.sum()
        print(f"[ep {ep:3d}] loss={run/max(n,1):.4f}  val_mIoU(cross)={m:.4f}  "
              f"val_acc={acc:.4f}  {time.time()-t0:.0f}s", flush=True)

        hist["train_loss"].append(run / max(n, 1))
        hist["val_miou"].append(float(m))
        hist["epoch_time"].append(time.time() - t0)

        if m > best:
            best = m
            torch.save(model.state_dict(),
                       os.path.join(RES, f"ckpt_{args.model}_{args.tag}.pt"))
            print(f"   * best -> {best:.4f}")

    hist["best_miou"] = best
    hist["args"] = vars(args)
    with open(os.path.join(RES, f"history_{args.model}_{args.tag}.json"), "w") as f:
        json.dump(hist, f, indent=2, ensure_ascii=False)
    print(f"完成，best val(crossline) mIoU = {best:.4f}")


if __name__ == "__main__":
    main()
