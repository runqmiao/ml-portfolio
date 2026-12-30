#!/usr/bin/env python3
"""S1-IW-2023 内波识别：训练曲线、测试样例预测、分层指标图。"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
RAW_IMG = ROOT / "data" / "raw" / "IW_Image"
RAW_ANN = ROOT / "data" / "raw" / "Annotation"

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Arial Unicode MS", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"


def plot_training(run_dir: Path) -> None:
    df = pd.read_csv(run_dir / "results.csv")
    df.columns = [c.strip() for c in df.columns]
    ep = df["epoch"].astype(int)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), layout="constrained")
    ax = axes[0, 0]
    for col, lab in [("train/box_loss", "box"), ("train/cls_loss", "cls"), ("train/dfl_loss", "dfl")]:
        if col in df:
            ax.plot(ep, df[col], label=lab)
    ax.set_title("(a) 训练损失")
    ax.set_xlabel("epoch")
    ax.legend()
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    for col, lab in [("val/box_loss", "box"), ("val/cls_loss", "cls"), ("val/dfl_loss", "dfl")]:
        if col in df:
            ax.plot(ep, df[col], label=lab)
    ax.set_title("(b) 验证损失")
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.legend()
    ax.grid(alpha=0.25, which="both")

    ax = axes[1, 0]
    for col, lab in [("metrics/precision(B)", "Precision"), ("metrics/recall(B)", "Recall")]:
        if col in df:
            ax.plot(ep, df[col], label=lab)
    ax.set_title("(c) 验证集 Precision / Recall")
    ax.set_xlabel("epoch")
    ax.legend()
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    for col, lab in [("metrics/mAP50(B)", "mAP@0.5"), ("metrics/mAP50-95(B)", "mAP@0.5:0.95")]:
        if col in df:
            ax.plot(ep, df[col], label=lab)
    best_col = "metrics/mAP50-95(B)" if "metrics/mAP50-95(B)" in df else "metrics/mAP50(B)"
    best_i = int(df[best_col].idxmax())
    bx, by = int(ep[best_i]), float(df[best_col].iloc[best_i])
    ax.scatter([bx], [by], color="red", zorder=5)
    ax.annotate(f"best epoch {bx}\n{by:.3f}", (bx, by), textcoords="offset points",
                xytext=(8, 8), fontsize=9, color="red")
    ax.set_title("(d) 验证集 mAP")
    ax.set_xlabel("epoch")
    ax.legend()
    ax.grid(alpha=0.25)

    fig.suptitle("YOLO11s · S1-IW-2023 内波检测基线训练曲线（seed=0）", fontsize=15)
    fig.savefig(FIG / "fig03_training_curves.png", dpi=150)
    plt.close(fig)


def load_split(split: str):
    return json.loads((RAW_ANN / f"instances_{split}.json").read_text())


def pick_test_stems(n_single: int = 3, n_multi: int = 3) -> list[str]:
    d = load_split("test")
    by_img: dict[int, list[dict]] = {}
    for a in d["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    single = [Path(im["file_name"]).stem for im in d["images"] if len(by_img.get(im["id"], [])) == 1]
    multi = [Path(im["file_name"]).stem for im in d["images"] if len(by_img.get(im["id"], [])) > 1]
    rng = random.Random(0)
    picks = rng.sample(single, min(n_single, len(single))) + rng.sample(multi, min(n_multi, len(multi)))
    return picks


def plot_predictions(weights: str, stems: list[str], conf: float = 0.25) -> None:
    from ultralytics import YOLO
    d = load_split("test")
    ann_by_stem: dict[str, list[dict]] = {}
    for im in d["images"]:
        ann_by_stem[Path(im["file_name"]).stem] = [a for a in d["annotations"] if a["image_id"] == im["id"]]
    model = YOLO(weights)
    paths = [str(RAW_IMG / f"{s}.jpg") for s in stems]
    results = model.predict(source=paths, imgsz=640, conf=conf, iou=0.7, device="mps", verbose=False)
    n = len(stems)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15.5, 5.0 * rows), layout="constrained")
    axes = np.atleast_1d(axes).ravel()
    for ax, s, r in zip(axes, stems, results):
        im = Image.open(RAW_IMG / f"{s}.jpg").convert("RGB")
        ax.imshow(im)
        for a in ann_by_stem[s]:
            x, y, w, h = a["bbox"]
            ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="#22c55e", lw=1.8, ls="--"))
        n_pred = 0
        if r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            n_pred = len(confs)
            for (x1, y1, x2, y2), c in zip(xyxy, confs):
                ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="#ef4444", lw=1.8))
                ax.text(x1 + 3, max(y1 - 5, 14), f"{c:.2f}", color="#ffdd00", fontsize=9)
        ax.set_title(f"{s}.jpg · GT {len(ann_by_stem[s])} · 预测 {n_pred}（conf≥{conf}）", fontsize=10)
        ax.axis("off")
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("S1-IW-2023 测试集预测样例（绿虚线=真值，红实线=预测，黄字=置信度）", fontsize=14)
    fig.savefig(FIG / "fig04_test_predictions.png", dpi=150)
    plt.close(fig)


def plot_failures(weights: str, stems: list[str], conf: float = 0.25) -> None:
    from ultralytics import YOLO
    d = load_split("test")
    ann_by_stem: dict[str, list[dict]] = {}
    for im in d["images"]:
        ann_by_stem[Path(im["file_name"]).stem] = [a for a in d["annotations"] if a["image_id"] == im["id"]]
    model = YOLO(weights)
    paths = [str(RAW_IMG / f"{s}.jpg") for s in stems]
    results = model.predict(source=paths, imgsz=640, conf=conf, iou=0.7, device="mps", verbose=False)
    fig, axes = plt.subplots(2, 2, figsize=(12, 11.2), layout="constrained")
    axes = axes.ravel()
    for ax, s, r in zip(axes, stems, results):
        im = Image.open(RAW_IMG / f"{s}.jpg").convert("RGB")
        ax.imshow(im)
        for a in ann_by_stem[s]:
            x, y, w, h = a["bbox"]
            ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="#22c55e", lw=2.0, ls="--"))
        n_pred = 0
        if r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            n_pred = len(confs)
            for (x1, y1, x2, y2), c in zip(xyxy, confs):
                ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="#ef4444", lw=2.0))
                ax.text(x1 + 3, max(y1 - 5, 14), f"{c:.2f}", color="#ffdd00", fontsize=9)
        ax.set_title(f"{s}.jpg · GT {len(ann_by_stem[s])} · 预测 {n_pred}（conf≥{conf}）", fontsize=11)
        ax.axis("off")
    fig.suptitle("S1-IW-2023 失败样例：漏检（453/742）、碎片化（465）、多目标合并（739）", fontsize=14)
    fig.savefig(FIG / "fig06_failure_cases.png", dpi=150)
    plt.close(fig)


def plot_subsets(eval_json: Path) -> None:
    d = json.loads(eval_json.read_text())
    subsets = d["subsets"]
    order = [k for k in ["test_all", "test_single", "test_multi", "test_tall", "test_wide"] if k in subsets]
    labels = {
        "test_all": "全部 74",
        "test_single": "单内波",
        "test_multi": "多内波",
        "test_tall": "竖条主导",
        "test_wide": "横条主导",
    }
    metrics = [("AP50_95", "AP@.5:.95"), ("AP50", "AP50"), ("AP75", "AP75")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    colors = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f"]
    for ax, (key, title) in zip(axes, metrics):
        vals = [subsets[k][key] for k in order]
        bars = ax.bar([labels[k] for k in order], vals, color=colors[:len(order)])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
        ax.set_ylim(0, 1.08)
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.25, axis="y")
        ax.tick_params(axis="x", rotation=15, labelsize=8.5)
    fig.suptitle("YOLO11s · S1-IW-2023 测试集分层指标（COCO 口径）", fontsize=14)
    fig.savefig(FIG / "fig05_subset_metrics.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(ROOT / "results/runs/yolo11s_s1iw_640"))
    ap.add_argument("--weights", default=str(ROOT / "results/runs/yolo11s_s1iw_640/weights/best.pt"))
    ap.add_argument("--eval-json", default=str(ROOT / "results/eval_yolo11s_s1iw_640/eval_summary.json"))
    ap.add_argument("--no-pred", action="store_true")
    args = ap.parse_args()

    if (Path(args.run_dir) / "results.csv").exists():
        plot_training(Path(args.run_dir))
        print("training curves -> figures/fig03_training_curves.png")
    if not args.no_pred and Path(args.weights).exists():
        stems = pick_test_stems()
        print("prediction stems:", stems)
        plot_predictions(args.weights, stems)
        print("predictions -> figures/fig04_test_predictions.png")
        plot_failures(args.weights, ["453", "742", "465", "739"])
        print("failure cases -> figures/fig06_failure_cases.png")
    if Path(args.eval_json).exists():
        plot_subsets(Path(args.eval_json))
        print("subsets -> figures/fig05_subset_metrics.png")


if __name__ == "__main__":
    main()