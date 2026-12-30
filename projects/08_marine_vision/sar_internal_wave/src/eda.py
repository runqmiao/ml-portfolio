#!/usr/bin/env python3
"""S1-IW-2023 数据体检：COCO 标注统计 + 样例图 + 统计图。"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
IMG_DIR = RAW / "IW_Image"
ANN_DIR = RAW / "Annotation"
FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Arial Unicode MS", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"

SPLITS = ["train", "val", "test"]
SPLIT_CN = {"train": "train", "val": "val", "test": "test"}


def load_split(split: str):
    return json.loads((ANN_DIR / f"instances_{split}.json").read_text())


def main() -> None:
    all_stats = {}
    anns_by_split = {}
    imgs_by_split = {}
    for split in SPLITS:
        d = load_split(split)
        anns_by_split[split] = d["annotations"]
        imgs_by_split[split] = d["images"]
        by_img = Counter(a["image_id"] for a in d["annotations"])
        per_img = [by_img.get(im["id"], 0) for im in d["images"]]
        ws, hs, areas, rels = [], [], [], []
        for a in d["annotations"]:
            x, y, w, h = a["bbox"]
            ws.append(w)
            hs.append(h)
            areas.append(w * h)
            rels.append((w * h) / (1024 * 1024))
        ws, hs, areas, rels = map(np.asarray, (ws, hs, areas, rels))
        all_stats[split] = {
            "n_images": len(d["images"]),
            "n_boxes": len(d["annotations"]),
            "boxes_per_image_mean": round(float(np.mean(per_img)), 3),
            "boxes_per_image_median": float(np.median(per_img)),
            "boxes_per_image_max": int(np.max(per_img)),
            "empty_images": int(sum(1 for n in per_img if n == 0)),
            "bbox_w_median": round(float(np.median(ws)), 1),
            "bbox_h_median": round(float(np.median(hs)), 1),
            "bbox_sqrt_area_median": round(float(np.median(np.sqrt(areas))), 1),
            "bbox_area_frac_median": round(float(np.median(rels)), 4),
            "bbox_area_frac_min": round(float(np.min(rels)), 4),
            "bbox_area_frac_max": round(float(np.max(rels)), 4),
            "width_gt_height_frac": round(float((ws > hs).mean()), 4),
        }
        print(split, all_stats[split])

    # 检查 split 之间文件名是否重叠
    name_sets = {s: {im["file_name"] for im in imgs_by_split[s]} for s in SPLITS}
    for i, s1 in enumerate(SPLITS):
        for s2 in SPLITS[i + 1:]:
            inter = len(name_sets[s1] & name_sets[s2])
            print(f"overlap {s1}/{s2}: {inter}")

    summary = {
        "dataset": "S1-IW-2023",
        "n_total_images": int(sum(v["n_images"] for v in all_stats.values())),
        "n_total_boxes": int(sum(v["n_boxes"] for v in all_stats.values())),
        "categories": load_split("train")["categories"],
        "splits": all_stats,
    }
    (RES / "eda_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    # ---------- fig01: 样例图（GT bbox + polygon） ----------
    rng = random.Random(42)
    samples = []
    for split in SPLITS:
        candidates = [im for im in imgs_by_split[split] if sum(1 for a in anns_by_split[split] if a["image_id"] == im["id"]) >= 1]
        picks = rng.sample(candidates, min(2, len(candidates)))
        samples.extend([(split, im) for im in picks])

    fig, axes = plt.subplots(2, 3, figsize=(14, 10.2), dpi=150)
    fig.subplots_adjust(hspace=0.16, wspace=0.06)
    for ax, (split, im) in zip(axes.ravel(), samples):
        img = np.asarray(Image.open(IMG_DIR / im["file_name"]).convert("L"))
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        anns = [a for a in anns_by_split[split] if a["image_id"] == im["id"]]
        for a in anns:
            x, y, w, h = a["bbox"]
            ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="#ff3b30", lw=2))
            seg = a.get("segmentation", [])
            if seg and isinstance(seg[0], list) and len(seg[0]) >= 6:
                poly = np.asarray(seg[0]).reshape(-1, 2)
                ax.add_patch(Polygon(poly, closed=True, fill=False, ec="#34c759", lw=1.2, ls="--"))
        ax.set_title(f"{split} | {im['file_name']} | {len(anns)} IW", fontsize=11)
        ax.axis("off")
    fig.suptitle("S1-IW-2023 样例（红框: bbox, 绿虚线: polygon）", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG / "fig01_s1iw_samples.png")
    plt.close(fig)

    # ---------- fig02: 统计图 ----------
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.6), dpi=150)
    colors = {"train": "#4c78a8", "val": "#f58518", "test": "#54a24b"}

    ax = axes[0, 0]
    for split in SPLITS:
        by_img = Counter(a["image_id"] for a in anns_by_split[split])
        per = [by_img.get(im["id"], 0) for im in imgs_by_split[split]]
        vals, counts = np.unique(per, return_counts=True)
        ax.plot(vals, counts, marker="o", ms=4, label=split, color=colors[split])
    ax.set_yscale("log")
    ax.set_xlabel("每张图的内波框数")
    ax.set_ylabel("图片数（log）")
    ax.set_title("(a) 每图目标数分布")
    ax.grid(alpha=0.25)
    ax.legend()

    ax = axes[0, 1]
    for split in SPLITS:
        ws = np.array([a["bbox"][2] for a in anns_by_split[split]])
        hs = np.array([a["bbox"][3] for a in anns_by_split[split]])
        ax.scatter(ws, hs, s=10, alpha=0.55, label=split, color=colors[split])
    ax.plot([0, 1024], [0, 1024], color="gray", ls=":", lw=1)
    ax.set_xlabel("bbox 宽 (px)")
    ax.set_ylabel("bbox 高 (px)")
    ax.set_title("(b) 标注框尺寸（1024×1024 图像）")
    ax.grid(alpha=0.25)
    ax.legend()

    ax = axes[1, 0]
    for split in SPLITS:
        rel = np.array([a["bbox"][2] * a["bbox"][3] / (1024 * 1024) for a in anns_by_split[split]])
        ax.hist(rel, bins=np.linspace(0, 1, 41), alpha=0.5, label=split, color=colors[split])
    ax.set_xlabel("bbox 面积 / 图像面积")
    ax.set_ylabel("框数")
    ax.set_title("(c) 标注框相对面积分布")
    ax.grid(alpha=0.25)
    ax.legend()

    ax = axes[1, 1]
    x = np.arange(len(SPLITS))
    n_imgs = [all_stats[s]["n_images"] for s in SPLITS]
    n_boxes = [all_stats[s]["n_boxes"] for s in SPLITS]
    ax.bar(x - 0.2, n_imgs, width=0.4, label="图片数", color="#4c78a8")
    ax.bar(x + 0.2, n_boxes, width=0.4, label="内波框数", color="#f58518")
    for i in range(len(SPLITS)):
        ax.text(i - 0.2, n_imgs[i] + 8, str(n_imgs[i]), ha="center", fontsize=9)
        ax.text(i + 0.2, n_boxes[i] + 8, str(n_boxes[i]), ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(SPLITS)
    ax.set_title("(d) 各 split 图片数与框数")
    ax.set_ylim(0, max(max(n_imgs), max(n_boxes)) * 1.2)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("S1-IW-2023 数据体检", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG / "fig02_s1iw_stats.png")
    plt.close(fig)
    print("saved", FIG / "fig01_s1iw_samples.png")
    print("saved", FIG / "fig02_s1iw_stats.png")


if __name__ == "__main__":
    main()