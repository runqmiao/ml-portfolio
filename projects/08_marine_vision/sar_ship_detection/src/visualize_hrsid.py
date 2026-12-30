#!/usr/bin/env python3
"""HRSID 零样本评估可视化：fig07 预测样例 + fig08 跨数据集指标对比。"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
HRSID = ROOT / "data" / "raw" / "HRSID"
FIG = ROOT / "figures"
EVAL_HR = ROOT / "results" / "eval_yolo11s_hrsid_zeroshot"
EVAL_SS = ROOT / "results" / "eval_yolo11s_test"

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Arial Unicode MS", "Heiti TC"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False


def load_gt(stems, split="test"):
    gt = defaultdict(list)
    for s in stems:
        for line in (HRSID / "labels" / split / f"{s}.txt").read_text().splitlines():
            p = line.split()
            if len(p) != 5:
                continue
            cx, cy, bw, bh = map(float, p[1:])
            gt[s].append((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
    return gt


def plot_examples():
    img_dir = HRSID / "images" / "test"
    stems = sorted(p.stem for p in img_dir.glob("*.jpg"))
    gt = load_gt(stems)
    preds = json.loads((EVAL_HR / "preds_test.json").read_text())
    # image_id 顺序与 build_gt 中 sorted(stems) 一致（1-based）
    stem2id = {s: i for i, s in enumerate(stems, 1)}
    id2stem = {v: k for k, v in stem2id.items()}
    pr = defaultdict(list)
    for d in preds:
        if d["score"] >= 0.25:
            x, y, w, h = d["bbox"]
            pr[id2stem[d["image_id"]]].append((x, y, x + w, y + h, d["score"]))

    order = sorted(stems, key=lambda s: len(gt[s]))
    picks = [order[-1], order[-2], order[len(order) // 2], order[len(order) // 2 - 1], order[0], order[1]]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.6), constrained_layout=True)
    for ax, s in zip(axes.ravel(), picks):
        ax.imshow(Image.open(img_dir / f"{s}.jpg").convert("L"), cmap="gray", vmin=0, vmax=255)
        for x1, y1, x2, y2 in gt[s]:
            rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="#19e36b", lw=1.6, ls=(0, (4, 3)))
            ax.add_patch(rect)
        for x1, y1, x2, y2, c in pr[s]:
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="#ff3b30", lw=1.3))
            ax.text(x1, max(y1 - 2, 8), f"{c:.2f}", color="#ffd60a", fontsize=6.5)
        ax.set_title(f"{s[:22]}…\nGT {len(gt[s])} · 预测 {len(pr[s])}（conf≥0.25）", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("YOLO11s（SSDD 训练）零样本预测 HRSID test：绿虚线=GT，红实线=预测（黄字=置信度）", fontsize=14)
    out = FIG / "fig07_hrsid_zeroshot_examples.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


def plot_bars():
    ss = json.loads((EVAL_SS / "eval_summary.json").read_text())["subsets"]
    hr = json.loads((EVAL_HR / "eval_summary.json").read_text())["metrics"]
    tags = ["SSDD test_all", "SSDD test_inshore", "SSDD test_offshore", "HRSID test（零样本）"]
    ap = [ss["test_all"]["AP50_95"], ss["test_inshore"]["AP50_95"], ss["test_offshore"]["AP50_95"], hr["AP50_95"]]
    ap50 = [ss["test_all"]["AP50"], ss["test_inshore"]["AP50"], ss["test_offshore"]["AP50"], hr["AP50"]]
    aps = [ss["test_all"]["AP_small"], ss["test_inshore"]["AP_small"], ss["test_offshore"]["AP_small"], hr["AP_small"]]

    x = range(len(tags))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10.5, 4.6), constrained_layout=True)
    cols = ["#3b6fb6", "#e07b39", "#c94c4c"]
    for off, vals, lab, c in [(-w, ap, "AP@.5:.95", cols[0]), (0, ap50, "AP50", cols[1]), (w, aps, "AP_small", cols[2])]:
        bars = ax.bar([i + off for i in x], vals, width=w, label=lab, color=c)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(list(x)); ax.set_xticklabels(tags, fontsize=10)
    ax.set_ylim(0, 1.12); ax.set_ylabel("COCO AP")
    ax.set_title("SSDD 同分布测试 vs HRSID 跨数据集零样本（YOLO11s，conf=0.001）", fontsize=13)
    ax.grid(axis="y", alpha=0.25); ax.legend(ncol=3, loc="upper right")
    out = FIG / "fig08_cross_dataset_metrics.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    plot_examples()
    plot_bars()