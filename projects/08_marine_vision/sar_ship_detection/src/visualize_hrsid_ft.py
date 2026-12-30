#!/usr/bin/env python3
"""HRSID 微调结果可视化：fig09 微调训练曲线、fig10 零样本 vs 微调样例、fig11 跨数据集汇总。"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
HR_RAW = ROOT / "data" / "raw" / "HRSID"
RUN_FT = ROOT / "results" / "runs" / "yolo11s_hrsid_ft_640"
EVAL_ZERO = ROOT / "results" / "eval_yolo11s_hrsid_zeroshot"
EVAL_FT = ROOT / "results" / "eval_yolo11s_hrsid_ft"
EVAL_SSDD_BASE = ROOT / "results" / "eval_yolo11s_test"
EVAL_FT_ON_SSDD = ROOT / "results" / "eval_yolo11s_hrsid_ft_on_ssdd"

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Arial Unicode MS", "Heiti TC"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False


def plot_ft_curves() -> None:
    df = pd.read_csv(RUN_FT / "results.csv")
    df.columns = [c.strip() for c in df.columns]
    ep = df["epoch"].astype(int)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), layout="constrained")

    ax = axes[0, 0]
    for col, lab in [("train/box_loss", "box"), ("train/cls_loss", "cls"), ("train/dfl_loss", "dfl")]:
        if col in df:
            ax.plot(ep, df[col], label=lab)
    ax.set_title("(a) 训练损失（HRSID，从 SSDD best.pt 继续训）")
    ax.set_xlabel("epoch"); ax.legend(); ax.grid(alpha=0.25)

    ax = axes[0, 1]
    for col, lab in [("val/box_loss", "box"), ("val/cls_loss", "cls"), ("val/dfl_loss", "dfl")]:
        if col in df:
            ax.plot(ep, df[col], label=lab)
    ax.set_title("(b) 验证损失（HRSID val 561 张）")
    ax.set_xlabel("epoch"); ax.legend(); ax.grid(alpha=0.25)

    ax = axes[1, 0]
    if "metrics/precision(B)" in df:
        ax.plot(ep, df["metrics/precision(B)"], label="Precision")
    if "metrics/recall(B)" in df:
        ax.plot(ep, df["metrics/recall(B)"], label="Recall")
    ax.set_title("(c) 验证集 Precision / Recall")
    ax.set_xlabel("epoch"); ax.legend(); ax.grid(alpha=0.25)

    ax = axes[1, 1]
    ax.plot(ep, df["metrics/mAP50(B)"], label="mAP@0.5")
    ax.plot(ep, df["metrics/mAP50-95(B)"], label="mAP@0.5:0.95")
    best_col = "metrics/mAP50-95(B)"
    best_i = int(df[best_col].idxmax())
    bx, by = int(ep[best_i]), float(df[best_col].iloc[best_i])
    ax.scatter([bx], [by], color="red", zorder=5)
    ax.annotate(f"best epoch {bx}\n{by:.3f}", (bx, by), textcoords="offset points",
                xytext=(8, 8), fontsize=9, color="red")
    ax.set_title("(d) 验证集 mAP")
    ax.set_xlabel("epoch"); ax.legend(); ax.grid(alpha=0.25)

    fig.suptitle("YOLO11s · HRSID 微调训练曲线（init = SSDD best.pt，AdamW lr0=8e-4）", fontsize=14)
    out = FIG / "fig09_hrsid_ft_training_curves.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


def _load_gt(stems):
    gt = defaultdict(list)
    for s in stems:
        for line in (HR_RAW / "labels" / "test" / f"{s}.txt").read_text().splitlines():
            p = line.split()
            if len(p) != 5:
                continue
            cx, cy, bw, bh = map(float, p[1:])
            gt[s].append((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
    return gt


def _load_preds(pred_path, stems, conf=0.25):
    id2stem = {i: s for i, s in enumerate(stems, 1)}
    out = defaultdict(list)
    for d in json.loads(Path(pred_path).read_text()):
        if d["score"] < conf:
            continue
        x, y, w, h = d["bbox"]
        out[id2stem[d["image_id"]]].append((x, y, x + w, y + h, d["score"]))
    return out


def plot_compare() -> None:
    img_dir = HR_RAW / "images" / "test"
    stems = sorted(p.stem for p in img_dir.glob("*.jpg"))
    gt = _load_gt(stems)
    pr0 = _load_preds(EVAL_ZERO / "preds_test.json", stems)
    pr1 = _load_preds(EVAL_FT / "preds_test.json", stems)

    order = sorted(stems, key=lambda s: len(gt[s]))
    picks = [order[-1], order[-2], order[len(order) // 2]]  # 2 张密集港区 + 1 张稀疏
    labels = ["(a) 密集港区 1", "(b) 密集港区 2", "(c) 稀疏场景"]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 11.2), layout="constrained")
    for col, (s, lab) in enumerate(zip(picks, labels)):
        im = Image.open(img_dir / f"{s}.jpg").convert("L")
        for row, (pr, name) in enumerate([(pr0, "SSDD 权重·零样本"), (pr1, "HRSID 微调后")]):
            ax = axes[row, col]
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            for x1, y1, x2, y2 in gt[s]:
                ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                           ec="#19e36b", lw=1.4, ls=(0, (4, 3))))
            for x1, y1, x2, y2, c in pr[s]:
                ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="#ff3b30", lw=1.1))
            ax.set_title(f"{lab} · {name}\nGT {len(gt[s])} · 预测 {len(pr[s])}（conf≥0.25）", fontsize=10.5)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("同一批 HRSID test 图：零样本 vs HRSID 微调（绿虚线=GT，红实线=预测）", fontsize=14)
    out = FIG / "fig10_hrsid_zeroshot_vs_finetuned.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


def plot_summary() -> None:
    base = json.loads((EVAL_SSDD_BASE / "eval_summary.json").read_text())["subsets"]["test_all"]
    zero = json.loads((EVAL_ZERO / "eval_summary.json").read_text())["metrics"]
    ft_hr = json.loads((EVAL_FT / "eval_summary.json").read_text())["metrics"]
    ft_ss = json.loads((EVAL_FT_ON_SSDD / "eval_summary.json").read_text())["subsets"]["test_all"]

    groups = ["SSDD test\n（SSDD 基线）", "HRSID test\n（零样本）", "HRSID test\n（HRSID 微调后）", "SSDD test\n（HRSID 微调后）"]
    ap = [base["AP50_95"], zero["AP50_95"], ft_hr["AP50_95"], ft_ss["AP50_95"]]
    ap50 = [base["AP50"], zero["AP50"], ft_hr["AP50"], ft_ss["AP50"]]
    aps = [base["AP_small"], zero["AP_small"], ft_hr["AP_small"], ft_ss["AP_small"]]

    x = range(len(groups)); w = 0.26
    fig, ax = plt.subplots(figsize=(11.5, 4.8), constrained_layout=True)
    for off, vals, lab, c in [(-w, ap, "AP@.5:.95", "#3b6fb6"),
                              (0, ap50, "AP50", "#e07b39"),
                              (w, aps, "AP_small", "#c94c4c")]:
        bars = ax.bar([i + off for i in x], vals, width=w, label=lab, color=c)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(list(x)); ax.set_xticklabels(groups, fontsize=9.5)
    ax.set_ylim(0, 1.12); ax.set_ylabel("COCO AP")
    ax.set_title("跨数据集总表：同分布 / 零样本 / 微调 / 微调后回测 SSDD", fontsize=13)
    ax.grid(axis="y", alpha=0.25); ax.legend(ncol=3, loc="upper right")
    out = FIG / "fig11_cross_dataset_summary.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    plot_ft_curves()
    plot_compare()
    plot_summary()