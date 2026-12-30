#!/usr/bin/env python3
"""在 test 上扫描置信度阈值：P / R / F1 / 匹配 IoU，并画阈值曲线。

输入：results/eval_yolo11s_s1iw_640/preds_test.json（conf=0.001 的全部预测）
      data/raw/Annotation/instances_test.json（GT）
输出：results/threshold_analysis.json、figures/fig07_threshold_analysis.png
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Arial Unicode MS", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data/raw/Annotation/instances_test.json"
PREDS = ROOT / "results/eval_yolo11s_s1iw_640/preds_test.json"
OUT_JSON = ROOT / "results/threshold_analysis.json"
OUT_FIG = ROOT / "figures/fig07_threshold_analysis.png"


def xywh_to_xyxy(b):
    x, y, w, h = b
    return np.array([x, y, x + w, y + h], dtype=float)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def main() -> None:
    ann = json.loads(ANN.read_text())
    preds = json.loads(PREDS.read_text())

    gts: dict[int, list[np.ndarray]] = defaultdict(list)
    for a in ann["annotations"]:
        gts[a["image_id"]].append(xywh_to_xyxy(a["bbox"]))
    for im in ann["images"]:
        gts.setdefault(im["id"], [])
    n_gt = len(ann["annotations"])

    def evaluate(conf: float, iou_thr: float = 0.5) -> dict:
        by_img: dict[int, list[dict]] = defaultdict(list)
        for p in preds:
            if p["score"] >= conf:
                by_img[p["image_id"]].append(p)
        tp = fp = 0
        matched_ious: list[float] = []
        for img_id, gt_boxes in gts.items():
            ps = sorted(by_img.get(img_id, []), key=lambda x: -x["score"])
            used = [False] * len(gt_boxes)
            for p in ps:
                pb = xywh_to_xyxy(p["bbox"])
                best_iou, best_j = 0.0, -1
                for j, gb in enumerate(gt_boxes):
                    if used[j]:
                        continue
                    v = iou(pb, gb)
                    if v > best_iou:
                        best_iou, best_j = v, j
                if best_iou >= iou_thr and best_j >= 0:
                    used[best_j] = True
                    tp += 1
                    matched_ious.append(best_iou)
                else:
                    fp += 1
        fn = n_gt - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / n_gt if n_gt else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "conf": round(conf, 3),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "mean_iou_tp": round(float(np.mean(matched_ious)), 4) if matched_ious else None,
        }

    thr = np.round(np.arange(0.02, 0.96, 0.01), 2)
    sweep = [evaluate(float(t)) for t in thr]
    best = max(sweep, key=lambda d: d["f1"])
    key = {f"{t:.2f}": evaluate(t) for t in (0.10, 0.20, 0.25, 0.30, 0.40, 0.50)}
    out = {"iou_threshold": 0.5, "n_gt": n_gt, "best_f1": best, "key_thresholds": key, "sweep": sweep}
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=1))

    cs = [d["conf"] for d in sweep]
    ps = [d["precision"] for d in sweep]
    rs = [d["recall"] for d in sweep]
    fs = [d["f1"] for d in sweep]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    ax = axes[0]
    ax.plot(cs, ps, color="#2563eb", lw=2, label="Precision")
    ax.plot(cs, rs, color="#dc2626", lw=2, label="Recall")
    ax.plot(cs, fs, color="#16a34a", lw=2, label="F1")
    for t, c in ((0.25, "#6b7280"), (best["conf"], "#111827")):
        ax.axvline(t, color=c, ls="--", lw=1.2)
        ax.text(t + 0.01, 0.03, f"conf={t:.2f}", color=c, fontsize=9, rotation=90, va="bottom")
    ax.set_xlabel("confidence threshold")
    ax.set_ylabel("score")
    ax.set_xlim(0.02, 0.95)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="center right", fontsize=9)
    ax.set_title("Precision / Recall / F1 vs confidence（test, IoU=0.5）")

    ax = axes[1]
    ax.plot(rs, ps, color="#7c3aed", lw=2)
    ax.scatter([best["recall"]], [best["precision"]], color="#111827", zorder=5)
    ax.annotate(f"best F1={best['f1']:.3f}\nconf={best['conf']:.2f}",
                (best["recall"], best["precision"]), textcoords="offset points",
                xytext=(10, 10), fontsize=9)
    k25 = key["0.25"]
    ax.scatter([k25["recall"]], [k25["precision"]], color="#dc2626", zorder=5)
    ax.annotate(f"conf=0.25\nP={k25['precision']:.3f}, R={k25['recall']:.3f}",
                (k25["recall"], k25["precision"]), textcoords="offset points",
                xytext=(-90, -45), fontsize=9, color="#dc2626")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.set_title("PR 曲线（test, IoU=0.5）")

    fig.suptitle("S1-IW-2023 置信度阈值分析：工作点怎么选", fontsize=13)
    fig.savefig(OUT_FIG, dpi=150)
    plt.close(fig)
    print("best F1:", best)
    for k, v in key.items():
        print(k, v)
    print("saved:", OUT_JSON.relative_to(ROOT), OUT_FIG.relative_to(ROOT))


if __name__ == "__main__":
    main()