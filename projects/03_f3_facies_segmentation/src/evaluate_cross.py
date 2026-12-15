"""跨方向零样本：用 inline 训练的模型直接预测 crossline 剖面。

用途：inline 剖面和 crossline 剖面是同一个三维数据体的两个正交切片，
模型在 inline 上训练、到 crossline 上直接推理，可以检验它学到的是
"地震反射结构"还是"inline 方向特有的纹理/行号规律"。

crossline_300 整张掩膜全为 0（占位空图）、crossline_1250 的 c0 占比跳到 32%
（同 inline 701-750 的填充伪影），两者都剔除。
"""
import argparse
import json
import os

import numpy as np
import torch

from dataset import load_tensor, load_mask, _list_ids, robust_norm
from model import SmallUNet, ResNetUNet
from evaluate import predict_full, confusion, iou_of, boundary_band

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
BANNED = {300, 1250}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet", choices=["small", "resnet"])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--in-ch", type=int, default=1, choices=[1, 3])
    ap.add_argument("--step", type=int, default=1, help="每隔几条取一条，1=全量")
    ap.add_argument("--start", type=int, default=301, help="crossline 编号下界")
    ap.add_argument("--end", type=int, default=1249, help="crossline 编号上界")
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = (SmallUNet(in_ch=args.in_ch) if args.model == "small"
             else ResNetUNet(pretrained=False))
    ckpt = args.ckpt or os.path.join(RES, f"ckpt_{args.model}{args.tag}_block.pt")
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.to(device).eval()
    print(f"载入 {os.path.basename(ckpt)}")

    ids = [i for i in _list_ids("crossline")
           if args.start <= i <= args.end and i not in BANNED][::args.step]
    print(f"crossline 待推理 {len(ids)} 条")

    cm = np.zeros((10, 10), dtype=np.int64)
    cm_b = np.zeros((10, 10), dtype=np.int64)   # 边界带
    cm_i = np.zeros((10, 10), dtype=np.int64)   # 内部
    rows = []
    for k, n in enumerate(ids):
        t, msk = load_tensor("crossline", n, args.in_ch)
        pred = predict_full(model, t, device).argmax(0)
        band = boundary_band(msk, 5)
        cm += confusion(pred, msk)
        cm_b += confusion(pred[band], msk[band])
        cm_i += confusion(pred[~band], msk[~band])
        rows.append({"id": n, "acc": float((pred == msk).mean())})
        if (k + 1) % 20 == 0:
            print(f"  {k + 1}/{len(ids)} 累计 acc={np.diag(cm).sum() / cm.sum():.4f}")

    acc = np.diag(cm).sum() / cm.sum()
    iou = iou_of(cm)
    miou = float(np.nanmean(iou))
    bm = float(np.nanmean(iou_of(cm_b)))
    im = float(np.nanmean(iou_of(cm_i)))
    out = {
        "n_img": len(ids), "ids_range": [ids[0], ids[-1]], "step": args.step,
        "ckpt": os.path.basename(ckpt),
        "pixel_acc": float(acc), "miou": miou,
        "boundary_miou": bm, "interior_miou": im,
        "per_class_iou": [None if np.isnan(v) else float(v) for v in iou],
        "per_image": rows, "confusion": cm.tolist(),
    }
    tag = f"_{args.model}{args.tag}_cross" + ("" if args.step == 1 else f"_step{args.step}")
    if (args.start, args.end) != (301, 1249):
        tag += f"_{args.start}-{args.end}"
    with open(os.path.join(RES, f"eval{tag}.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n跨方向零样本: acc={acc:.4f}  mIoU={miou:.4f}  "
          f"边界带={bm:.4f}  内部={im:.4f}")
    print("逐类 IoU:", [round(v, 3) if v is not None else None for v in out["per_class_iou"]])


if __name__ == "__main__":
    main()
