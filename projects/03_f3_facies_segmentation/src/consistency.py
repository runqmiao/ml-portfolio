"""正交剖面一致性检验。

同一个三维地震体，inline 剖面和 crossline 剖面是两组正交切片，交叉于同一批体素：

    inline_<il>[t, xl-300]  ==  crossline_<xl>[t, il-100]      （已逐位验证，最大差 0）

所以分别沿两个方向推理后，同一体素的两次预测可以直接比对。这个检验不依赖人工标签，
衡量的是"模型换个角度看同一块地层，会不会给出同样的答案"。

输出：
  - 一致率（overall / 层位边界带 / 区块内部）
  - 把"两侧是否一致"当作置信度：一致时准确率 vs 不一致时准确率
  - 可视化：同一条剖面在两个方向的预测对照
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset import load_one, load_tensor, _list_ids, robust_norm
from model import ResNetUNet, SmallUNet
from evaluate import predict_full, boundary_band

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
IL_MIN, IL_MAX = 100, 750
XL_MIN, XL_MAX = 300, 1250
BANNED_IL = set(range(701, 751))      # 掩膜伪影
BANNED_XL = {300, 1250}               # 空图 / 填充伪影


def build(model, device, kind, ids, in_ch=1, cache=None):
    out = {}
    for k, n in enumerate(ids):
        if cache is not None and n in cache:
            out[n] = cache[n]
            continue
        t, _ = load_tensor(kind, n, in_ch)
        out[n] = predict_full(model, t, device).argmax(0).astype(np.uint8)
        if (k + 1) % 20 == 0:
            print(f"  {kind} {k+1}/{len(ids)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet", choices=["small", "resnet"])
    ap.add_argument("--ckpt", default="ckpt_resnet_joint.pt")
    ap.add_argument("--tag", default="joint")
    ap.add_argument("--il-step", type=int, default=5)
    ap.add_argument("--xl-step", type=int, default=5)
    ap.add_argument("--in-ch", type=int, default=1, choices=[1, 3])
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    m = (ResNetUNet(pretrained=False) if args.model == "resnet"
         else SmallUNet(in_ch=args.in_ch))
    ckpt = args.ckpt if os.path.isabs(args.ckpt) else os.path.join(RES, args.ckpt)
    m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    m.to(device).eval()
    print(f"模型 {os.path.basename(ckpt)}")

    ils = [i for i in _list_ids("inline")
           if 100 <= i <= 700 and i not in BANNED_IL][::args.il_step]
    xls = [i for i in _list_ids("crossline")
           if 301 <= i <= 1249 and i not in BANNED_XL][::args.xl_step]
    print(f"采样 inline {len(ils)} 条、crossline {len(xls)} 条")

    p_il = build(m, device, "inline", ils, args.in_ch)
    p_xl = build(m, device, "crossline", xls, args.in_ch)

    # 校验：两个方向的标签在同一体素上是否一致（应当是，因为只有一套解释）
    lab_same = []
    for il in ils[:20]:
        _, mi = load_one("inline", il)
        for xl in xls[:10]:
            _, mx = load_one("crossline", xl)
            lab_same.append(np.array_equal(mi[:, xl - 300], mx[:, il - 100]))
    print(f"标签一致性抽检: {np.mean(lab_same)*100:.1f}% 的体素列完全相同")

    agree = 0
    total = 0
    agree_band = 0
    total_band = 0
    # 以"两侧是否一致"当置信度的混淆统计
    acc_agree = [0, 0]     # [对, 总] 一致体素上 inline 预测的准确率
    acc_dis = [0, 0]       # 不一致体素上
    acc_xl_agree = [0, 0]  # 同理，按 crossline 侧的标签算
    acc_xl_dis = [0, 0]
    lab_eq_n, lab_n = 0, 0  # 两个方向的人工标签自身的一致率 = 人力上限
    per_il = []

    # 预载 crossline 掩膜，避免在双层循环里反复读盘
    m_xl = {xl: load_one("crossline", xl)[1] for xl in xls}
    cols = np.array([xl - 300 for xl in xls])   # inline 图上的列号
    for il in ils:
        _, mi = load_one("inline", il)
        A = p_il[il][:, cols]                    # (T, n_xl)
        B = np.stack([p_xl[xl][:, il - 100] for xl in xls], axis=1)  # (T, n_xl)
        gt = mi[:, cols]
        band = boundary_band(gt, 5)

        eq = (A == B)
        agree += int(eq.sum()); total += eq.size
        agree_band += int(eq[band].sum()); total_band += int(band.sum())

        ok = (A == gt)
        acc_agree[0] += int(ok[eq].sum()); acc_agree[1] += int(eq.sum())
        acc_dis[0] += int(ok[~eq].sum()); acc_dis[1] += int((~eq).sum())

        gt2 = np.stack([m_xl[xl][:, il - 100] for xl in xls], axis=1)
        ok2 = (B == gt2)
        acc_xl_agree[0] += int(ok2[eq].sum()); acc_xl_agree[1] += int(eq.sum())
        acc_xl_dis[0] += int(ok2[~eq].sum()); acc_xl_dis[1] += int((~eq).sum())
        lab_eq_n += int((gt == gt2).sum()); lab_n += gt.size
        per_il.append({"id": il, "agree": float(eq.mean())})

    out = {
        "model": os.path.basename(ckpt),
        "n_inline": len(ils), "n_crossline": len(xls),
        "sampled_voxels": int(total),
        "agreement": agree / total,
        "agreement_boundary": agree_band / max(total_band, 1),
        "agreement_interior": (agree - agree_band) / max(total - total_band, 1),
        "acc_when_agree": acc_agree[0] / max(acc_agree[1], 1),
        "acc_when_disagree": acc_dis[0] / max(acc_dis[1], 1),
        "voxel_share_agree": acc_agree[1] / total,
        "per_inline": per_il,
        "label_column_identical": float(np.mean(lab_same)),
        "label_agreement": lab_eq_n / max(lab_n, 1),
        "acc_cross_when_agree": acc_xl_agree[0] / max(acc_xl_agree[1], 1),
        "acc_cross_when_disagree": acc_xl_dis[0] / max(acc_xl_dis[1], 1),
    }
    with open(os.path.join(RES, f"consistency_{args.tag}.json"), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"\n正交一致率        {out['agreement']:.4f}  ({total/1e6:.1f}M 体素)")
    print(f"  层位边界带      {out['agreement_boundary']:.4f}")
    print(f"  区块内部        {out['agreement_interior']:.4f}")
    print(f"人工标签两侧一致率 {out['label_agreement']:.4f}   <- 人力上限")
    print(f"两侧一致时准确率   {out['acc_when_agree']:.4f}")
    print(f"两侧不一致时准确率  {out['acc_when_disagree']:.4f} (inline 侧) / "
          f"{out['acc_cross_when_disagree']:.4f} (crossline 侧)")

    np.savez_compressed(os.path.join(RES, f"consist_preds_{args.tag}.npz"),
                        il_ids=np.array(ils), xl_ids=np.array(xls),
                        p_il=np.stack([p_il[i] for i in ils]),
                        p_xl=np.stack([p_xl[i] for i in xls]))


if __name__ == "__main__":
    main()
