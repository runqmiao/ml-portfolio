"""
深度查表基线 —— 这个项目最重要的一条对照线。

为什么必须做：
  F3 这套标签是按层位切出来的，层位近似水平。
  也就是说，"第 r 行属于哪一类"几乎是固定的，和地震振幅长什么样关系不大。
  一个不看图像、只看行号的模型能拿到多少分，就是"白送"的分数。
  模型必须明显超过这条线，才说明它真的在读地震反射结构。

做法：
  在训练集上统计每个行号 r 的类别分布，取众数作为该行的预测类别。
  测试时对所有像元按行号查表。
"""
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset import load_mask, split_ids  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
N_CLASS = 10


def build_table(ids, n_rows=462):
    """统计每个行号的类别计数 → 众数。"""
    tab = np.zeros((n_rows, N_CLASS), dtype=np.int64)
    for n in ids:
        m = load_mask("inline", n)
        for r in range(min(n_rows, m.shape[0])):
            tab[r] += np.bincount(m[r], minlength=N_CLASS)
    pred = tab.argmax(1)
    return pred, tab


def evaluate(pred_row, ids):
    cm = np.zeros((N_CLASS, N_CLASS), dtype=np.int64)
    for n in ids:
        m = load_mask("inline", n)
        p = pred_row[: m.shape[0]][:, None] * np.ones_like(m)
        idx = m.ravel() * N_CLASS + p.ravel()
        cm += np.bincount(idx, minlength=N_CLASS ** 2).reshape(N_CLASS, N_CLASS)
    return cm


def report(cm, name):
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    denom = tp + fp + fn
    iou = np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)
    acc = np.trace(cm) / cm.sum()
    print(f"\n=== {name} ===")
    print(f"像素准确率 {acc:.4f}   mIoU {np.nanmean(iou):.4f}")
    for k in range(N_CLASS):
        print(f"  facies {k}: IoU {iou[k]:.4f}  占测试集 {cm[k].sum()/cm.sum():6.2%}")
    return {"name": name, "pixel_acc": float(acc), "miou": float(np.nanmean(iou)),
            "iou": [None if np.isnan(v) else float(v) for v in iou]}


def main():
    sp = split_ids("inline")
    pred_row, tab = build_table(sp["train"])
    print("行号→类别 表（每 40 行抽一个）:")
    print(pred_row[::40].tolist())

    # 表本身的稳定度：训练集内部留一测，看换一批图结论是否一致
    sub = sp["train"][::2]
    pred2, _ = build_table(sub)
    agree = (pred_row == pred2).mean()
    print(f"半份训练集重建表的行一致率: {agree:.1%}（越高说明这张表越稳）")

    out = []
    out.append(report(evaluate(pred_row, sp["val"]), "深度查表 / 验证集"))
    out.append(report(evaluate(pred_row, sp["test"]), "深度查表 / 测试集"))

    with open(os.path.join(RES, "baseline_depth.json"), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    np.save(os.path.join(RES, "depth_table.npy"), pred_row)
    print(f"\n已保存 {RES}/baseline_depth.json")


if __name__ == "__main__":
    main()
