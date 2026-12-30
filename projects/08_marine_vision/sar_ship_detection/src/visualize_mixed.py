#!/usr/bin/env python3
"""混合训练结果可视化：fig12 混合训练曲线、fig13 混合 vs 单域 trade-off、fig14 样例对比。"""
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
SS_PROC = ROOT / "data" / "processed" / "ssdd_hbb"

RUN_MIX = ROOT / "results" / "runs" / "yolo11s_mixed_640"
EVAL_BASE = ROOT / "results" / "eval_yolo11s_test"
EVAL_ZERO = ROOT / "results" / "eval_yolo11s_hrsid_zeroshot"
EVAL_FT = ROOT / "results" / "eval_yolo11s_hrsid_ft"
EVAL_FT_SSDD = ROOT / "results" / "eval_yolo11s_hrsid_ft_on_ssdd"
EVAL_MIX_HR = ROOT / "results" / "eval_yolo11s_mixed"
EVAL_MIX_SSDD = ROOT / "results" / "eval_yolo11s_mixed_on_ssdd"

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Arial Unicode MS", "Heiti TC"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False


def _read_json(p: Path) -> dict:
    return json.loads(p.read_text())


def plot_mixed_curves() -> None:
    df = pd.read_csv(RUN_MIX / "results.csv")
    df.columns = [c.strip() for c in df.columns]
    ep = df["epoch"].astype(int)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), layout="constrained")

    ax = axes[0, 0]
    for col, lab in [("train/box_loss", "box"), ("train/cls_loss", "cls"), ("train/dfl_loss", "dfl")]:
        if col in df:
            ax.plot(ep, df[col], label=lab)
    ax.set_title("(a) 训练损失（SSDD+HRSID 混合 train 4734）")
    ax.set_xlabel("epoch"); ax.legend(); ax.grid(alpha=0.25)

    ax = axes[0, 1]
    for col, lab in [("val/box_loss", "box"), ("val/cls_loss", "cls"), ("val/dfl_loss", "dfl")]:
        if col in df:
            ax.plot(ep, df[col], label=lab)
    ax.set_title("(b) 验证损失（混合 val 677 = SSDD 116 + HRSID 561）")
    ax.set_xlabel("epoch"); ax.legend(); ax.grid(alpha=0.25)

    ax = axes[1, 0]
    ax.plot(ep, df["metrics/precision(B)"], label="Precision")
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

    fig.suptitle("YOLO11s · SSDD+HRSID 混合训练曲线（init = SSDD best.pt，AdamW lr0=8e-4）", fontsize=14)
    out = FIG / "fig12_mixed_training_curves.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


def _vals(d: dict) -> list[float]:
    return [d["AP50_95"], d["AP50"], d["AP_small"]]


def plot_tradeoff() -> None:
    base = _read_json(EVAL_BASE / "eval_summary.json")["subsets"]["test_all"]
    zero = _read_json(EVAL_ZERO / "eval_summary.json")["metrics"]
    ft_hr = _read_json(EVAL_FT / "eval_summary.json")["metrics"]
    ft_ss = _read_json(EVAL_FT_SSDD / "eval_summary.json")["subsets"]["test_all"]
    mix_hr = _read_json(EVAL_MIX_HR / "eval_summary.json")["metrics"]
    mix_ss = _read_json(EVAL_MIX_SSDD / "eval_summary.json")["subsets"]["test_all"]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0), constrained_layout=True)
    metric_names = ["AP@.5:.95", "AP50", "AP_small"]
    colors = ["#3b6fb6", "#e07b39", "#c94c4c"]

    panels = [
        (axes[0], "HRSID test（1121 张 / 3601 框）",
         [("SSDD 零样本", zero), ("HRSID 微调", ft_hr), ("混合训练", mix_hr)]),
        (axes[1], "SSDD test（232 张 / 546 框）",
         [("SSDD 基线", base), ("HRSID 微调后", ft_ss), ("混合训练", mix_ss)]),
    ]
    for ax, title, items in panels:
        w = 0.26
        labels = [it[0] for it in items]
        mats = [_vals(it[1]) for it in items]
        for j, (mname, c) in enumerate(zip(metric_names, colors)):
            vals = [m[j] for m in mats]
            bars = ax.bar([i + (j - 1) * w for i in range(len(items))], vals, width=w, label=mname, color=c)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(items))); ax.set_xticklabels(labels, fontsize=10)
        ax.set_ylim(0, 1.12); ax.set_ylabel("COCO AP"); ax.set_title(title, fontsize=12)
        ax.grid(axis="y", alpha=0.25); ax.legend(ncol=3, loc="upper right", fontsize=9)

    fig.suptitle("混合训练 vs 单域微调：能否同时保住 SSDD 与 HRSID？", fontsize=14)
    out = FIG / "fig13_mixed_vs_single_domain.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


def _gt_yolo(img_path: Path, lbl_path: Path):
    W, H = Image.open(img_path).size
    boxes = []
    for line in lbl_path.read_text().splitlines():
        p = line.split()
        if len(p) != 5:
            continue
        cx, cy, w, h = map(float, p[1:])
        boxes.append(((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
    return boxes


def _preds_for(pred_path: Path, stems: list[str], conf: float = 0.25):
    id2stem = {i: s for i, s in enumerate(sorted(stems), 1)}
    out = defaultdict(list)
    for d in _read_json(pred_path):
        if d["score"] < conf:
            continue
        x, y, w, h = d["bbox"]
        out[id2stem[d["image_id"]]].append((x, y, x + w, y + h, d["score"]))
    return out


def plot_examples() -> None:
    # 选 2 张 HRSID 密集港区 + 1 张 SSDD 近岸多船
    hr_img_dir = HR_RAW / "images" / "test"
    hr_stems = sorted(p.stem for p in hr_img_dir.glob("*.jpg"))
    hr_gt = {s: _gt_yolo(hr_img_dir / f"{s}.jpg", HR_RAW / "labels" / "test" / f"{s}.txt") for s in hr_stems}
    hr_order = sorted(hr_stems, key=lambda s: -len(hr_gt[s]))
    hr_picks = hr_order[:2]

    ss_split = _read_json(SS_PROC / "splits.json")["splits"]
    ss_stems = sorted(ss_split["test_inshore"])
    ss_img_dir = SS_PROC / "images" / "test"
    ss_gt = {s: _gt_yolo(ss_img_dir / f"{s}.jpg", SS_PROC / "labels" / "test" / f"{s}.txt") for s in ss_stems}
    ss_pick = sorted(ss_stems, key=lambda s: -len(ss_gt[s]))[0]

    hr_ft = _preds_for(EVAL_FT / "preds_test.json", hr_stems)
    hr_mx = _preds_for(EVAL_MIX_HR / "preds_test.json", hr_stems)
    ss_all = sorted(ss_split["test"])  # preds_test.json 的 image_id 按全量 232 张 test 排序编号
    ss_ft = _preds_for(EVAL_FT_SSDD / "preds_test.json", ss_all)
    ss_mx = _preds_for(EVAL_MIX_SSDD / "preds_test.json", ss_all)

    cases = [(hr_picks[0], "HRSID 密集港区 1", hr_img_dir, hr_gt, hr_ft, hr_mx),
             (hr_picks[1], "HRSID 密集港区 2", hr_img_dir, hr_gt, hr_ft, hr_mx),
             (ss_pick, "SSDD 近岸", ss_img_dir, ss_gt, ss_ft, ss_mx)]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 11.2), layout="constrained")
    rows = [("HRSID 微调", 4), ("混合训练", 5)]
    for col, (s, lab, img_dir, gt, pr_ft, pr_mx) in enumerate(cases):
        im = Image.open(img_dir / f"{s}.jpg").convert("L")
        for row, (rname, idx) in enumerate(rows):
            pr = (pr_ft if idx == 4 else pr_mx)[s]
            ax = axes[row, col]
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            for x1, y1, x2, y2 in gt[s]:
                ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                           ec="#19e36b", lw=1.4, ls=(0, (4, 3))))
            for x1, y1, x2, y2, c in pr:
                ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="#ff3b30", lw=1.1))
            ax.set_title(f"{lab} · {rname}\nGT {len(gt[s])} · 预测 {len(pr)}（conf≥0.25）", fontsize=10.5)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("同一批图：HRSID 单域微调 vs SSDD+HRSID 混合训练（绿虚线=GT，红实线=预测）", fontsize=14)
    out = FIG / "fig14_mixed_vs_ft_examples.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    plot_mixed_curves()
    plot_tradeoff()
    plot_examples()