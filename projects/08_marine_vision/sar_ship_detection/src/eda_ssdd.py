#!/usr/bin/env python3
"""SSDD 数据体检：统计 + 图（数据概览、尺寸分布、近岸/远海、重复图片）。"""
from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "SSDD"
PROC = ROOT / "data" / "processed" / "ssdd_hbb"
FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Arial Unicode MS", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"  # 本机 DejaVu 字体缓存有问题，改用 STIX 渲染对数轴等 mathtext

SPLITS = json.loads((PROC / "splits.json").read_text())["splits"]
SPLIT_LABEL = {
    "train": "训练集（官方 train 内 812 张）",
    "val": "验证集（官方 train 内 116 张）",
    "test": "官方测试集（232 张）",
    "test_inshore": "官方测试·近岸（46 张）",
    "test_offshore": "官方测试·远海（186 张）",
}


def read_hbb(stem: str):
    boxes = []
    for line in (RAW / "labels_hbb" / "train" / f"{stem}.txt").read_text().splitlines():
        p = line.split()
        if len(p) == 5:
            boxes.append((float(p[1]), float(p[2]), float(p[3]), float(p[4])))
    return boxes


def img_meta(stem: str):
    with Image.open(RAW / "images" / "train" / f"{stem}.jpg") as im:
        return im.size, im.mode


def main() -> None:
    # 所有 1160 张元信息（一次读完，后面反复用）
    all_stems = sorted(SPLITS["train"] + SPLITS["val"] + SPLITS["test"])
    sizes, modes, rgb_equal = {}, Counter(), 0
    for s in all_stems:
        with Image.open(RAW / "images" / "train" / f"{s}.jpg") as im:
            sizes[s] = im.size
            modes[im.mode] += 1
            a = np.asarray(im)
            if a.ndim == 3 and a.shape[2] == 3 and np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 1], a[..., 2]):
                rgb_equal += 1
    print("modes:", dict(modes), "R=G=B:", rgb_equal, "/", len(all_stems))

    split_stats = {}
    all_boxes = []
    for name, stems in SPLITS.items():
        if name == "test":
            continue  # 与 test_inshore/test_offshore 合并，不重复统计
        per_img, areas, ws, hs, rel_areas = [], [], [], [], []
        empty = 0
        for s in stems:
            W, H = sizes[s]
            bs = read_hbb(s)
            per_img.append(len(bs))
            if not bs:
                empty += 1
            for cx, cy, bw, bh in bs:
                areas.append(bw * W * bh * H)
                ws.append(bw * W)
                hs.append(bh * H)
                rel_areas.append(bw * bh)
        areas = np.asarray(areas)
        n_small = int((areas < 32**2).sum())
        n_med = int(((areas >= 32**2) & (areas < 96**2)).sum())
        n_large = int((areas >= 96**2).sum())
        split_stats[name] = {
            "n_images": len(stems),
            "n_boxes": int(len(areas)),
            "boxes_per_image_mean": round(float(np.mean(per_img)), 3),
            "boxes_per_image_median": float(np.median(per_img)),
            "boxes_per_image_max": int(max(per_img)),
            "empty_images": empty,
            "box_area_px_median": round(float(np.median(areas)), 1) if len(areas) else 0,
            "box_sqrt_area_px_median": round(float(np.median(np.sqrt(areas))), 1) if len(areas) else 0,
            "box_w_px_median": round(float(np.median(ws)), 1) if ws else 0,
            "box_h_px_median": round(float(np.median(hs)), 1) if hs else 0,
            "small_frac": round(n_small / len(areas), 4) if len(areas) else 0,
            "medium_frac": round(n_med / len(areas), 4) if len(areas) else 0,
            "large_frac": round(n_large / len(areas), 4) if len(areas) else 0,
        }
        all_boxes.extend(areas.tolist())
        print(name, split_stats[name])

    # 重复图片
    dup_groups = json.loads((PROC / "splits.json").read_text())["duplicate_groups"]
    mem = {s: k for k in ["train", "val", "test"] for s in SPLITS[k]}
    cross = [g for g in dup_groups.values() if len({mem[s] for s in g}) > 1]

    stats = {
        "n_total_images": len(all_stems),
        "image_modes": dict(modes),
        "rgb_channels_equal_count": rgb_equal,
        "image_width_min": int(min(w for w, _ in sizes.values())),
        "image_width_max": int(max(w for w, _ in sizes.values())),
        "image_height_min": int(min(h for _, h in sizes.values())),
        "image_height_max": int(max(h for _, h in sizes.values())),
        "image_width_median": float(np.median([w for w, _ in sizes.values()])),
        "image_height_median": float(np.median([h for _, h in sizes.values()])),
        "total_boxes_all1160": len(all_boxes),
        "duplicate_groups": len(dup_groups),
        "duplicate_images_involved": sum(len(g) for g in dup_groups.values()),
        "cross_split_duplicate_groups": len(cross),
        "cross_split_duplicate_list": cross,
        "splits": split_stats,
    }
    (RES / "eda_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    print("dups:", stats["duplicate_groups"], "cross:", stats["cross_split_duplicate_groups"])

    # ---------- 图 1：样例图（2×3） ----------
    rng = random.Random(7)
    # 挑 2 张近岸、2 张远海、2 张多船样本，保证展示有代表性
    chosen = []
    for pool, k in [(SPLITS["test_inshore"], 2), (SPLITS["test_offshore"], 2)]:
        cand = [s for s in pool if len(read_hbb(s)) >= 2] or pool
        chosen += rng.sample(cand, min(k, len(cand)))
    multi = sorted(all_stems, key=lambda s: -len(read_hbb(s)))[:6]
    for s in multi:
        if s not in chosen and len(chosen) < 6:
            chosen.append(s)
    chosen = chosen[:6]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6))
    for ax, s in zip(axes.ravel(), chosen):
        im = Image.open(RAW / "images" / "train" / f"{s}.jpg").convert("RGB")
        W, H = im.size
        ax.imshow(im)
        for cx, cy, bw, bh in read_hbb(s):
            x1, y1 = (cx - bw / 2) * W, (cy - bh / 2) * H
            ax.add_patch(Rectangle((x1, y1), bw * W, bh * H, fill=False, ec="#ff4d4d", lw=1.8))
            ax.text(x1, max(y1 - 4, 6), "ship", color="#ffdd00", fontsize=8, weight="bold")
        split_name = "train/val" if s in SPLITS["train"] or s in SPLITS["val"] else ("inshore" if s in SPLITS["test_inshore"] else "offshore")
        ax.set_title(f"{s}.jpg · {split_name} · {len(read_hbb(s))} 艘", fontsize=11)
        ax.axis("off")
    fig.suptitle("SSDD 样例与 HBB 真值框（红框=ship）", fontsize=15, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIG / "fig01_ssdd_samples.png", dpi=150)
    plt.close(fig)

    # ---------- 图 2：数据统计 2×3 ----------
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10), layout="constrained")

    # (a) 图像尺寸散点
    ax = axes[0, 0]
    xs = [sizes[s][0] for s in all_stems]
    ys = [sizes[s][1] for s in all_stems]
    ax.scatter(xs, ys, s=8, alpha=0.45, color="#3b6ea8")
    ax.set_xlabel("图像宽度 / px")
    ax.set_ylabel("图像高度 / px")
    ax.set_title(f"(a) 图像尺寸（{len(all_stems)} 张，宽 {min(xs)}–{max(xs)}，高 {min(ys)}–{max(ys)}）", fontsize=11)
    ax.grid(alpha=0.25)

    # (b) 每图目标数
    ax = axes[0, 1]
    per_img_all = [len(read_hbb(s)) for s in all_stems]
    ax.hist(per_img_all, bins=range(0, max(per_img_all) + 2), color="#5aa469", edgecolor="white")
    ax.set_yscale("log")
    ax.set_xlabel("每图船舶数")
    ax.set_ylabel("图像数（对数）")
    ax.set_title(f"(b) 每图目标数（均值 {np.mean(per_img_all):.2f}，最多 {max(per_img_all)} 艘）", fontsize=11)
    ax.grid(alpha=0.25, axis="y")

    # (c) 边界框尺寸（sqrt area）
    ax = axes[0, 2]
    sq_all = np.sqrt(np.asarray(all_boxes))
    ax.hist(sq_all, bins=40, color="#7b6cb0", edgecolor="white")
    ax.axvline(32, color="#d62728", ls="--", lw=1.3)
    ax.axvline(96, color="#d62728", ls="--", lw=1.3)
    ax.text(32, ax.get_ylim()[1] * 0.92, " 32px", color="#d62728", fontsize=9)
    ax.text(96, ax.get_ylim()[1] * 0.92, " 96px", color="#d62728", fontsize=9)
    ax.set_xlabel("框等效边长 sqrt(w·h) / px")
    ax.set_ylabel("目标数")
    ax.set_title("(c) 边界框尺寸分布（全部 1160 张）", fontsize=11)
    ax.grid(alpha=0.25, axis="y")

    # (d) train / val / test 的框尺寸分布（CDF）
    ax = axes[1, 0]
    for name, color in [("train", "#3b6ea8"), ("val", "#e08a1e"), ("test", "#5aa469")]:
        areas = []
        for s in SPLITS[name]:
            W, H = sizes[s]
            for cx, cy, bw, bh in read_hbb(s):
                areas.append(bw * W * bh * H)
        sq = np.sort(np.sqrt(np.asarray(areas)))
        ax.plot(sq, np.linspace(0, 1, len(sq)), label=SPLIT_LABEL[name], color=color, lw=1.8)
    ax.set_xlabel("框等效边长 / px")
    ax.set_ylabel("累计比例")
    ax.set_title("(d) 各 split 框尺寸累计分布（CDF）", fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # (e) 近岸 vs 远海：每图目标数（柱顶标注小目标占比与框数）
    ax = axes[1, 1]
    names = ["test_inshore", "test_offshore"]
    bpi = [split_stats[n]["boxes_per_image_mean"] for n in names]
    small = [split_stats[n]["small_frac"] * 100 for n in names]
    nbox = [split_stats[n]["n_boxes"] for n in names]
    x = np.arange(2)
    bars = ax.bar(x, bpi, width=0.5, color=["#4e79a7", "#76b7b2"])
    ax.set_xticks(x)
    ax.set_xticklabels([f"近岸（{split_stats['test_inshore']['n_images']} 张 / {nbox[0]} 框）",
                        f"远海（{split_stats['test_offshore']['n_images']} 张 / {nbox[1]} 框）"])
    for b, sf in zip(bars, small):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + max(bpi) * 0.03,
                f"{h:.2f} 艘/图\n小目标 {sf:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(bpi) * 1.38)
    ax.set_ylabel("每图平均目标数")
    ax.set_title("(e) 官方测试集：近岸 vs 远海", fontsize=11)
    ax.grid(alpha=0.25, axis="y")

    # (f) 重复图片：按重复组涉及的 split 统计
    ax = axes[1, 2]
    pair_kind = Counter()
    for g in dup_groups.values():
        k = "+".join(sorted({mem[s] for s in g}))
        pair_kind[k] += 1
    cn = {"train": "train 内部", "test+train": "train–test", "train+val": "train–val"}
    items = sorted(pair_kind.items(), key=lambda kv: kv[1])
    labels = [cn.get(k, k) for k, _ in items]
    vals = [v for _, v in items]
    ax.barh(labels, vals, color="#c44e52")
    for i, v in enumerate(vals):
        ax.text(v + 0.15, i, str(v), va="center", fontsize=10)
    ax.set_xlim(0, max(vals) * 1.25 if vals else 1)
    ax.set_xlabel("重复组数")
    ax.set_title(f"(f) 精确重复图片（{len(dup_groups)} 组 / {stats['duplicate_images_involved']} 张，跨 split {len(cross)} 组）", fontsize=10)
    ax.grid(alpha=0.25, axis="x")

    fig.suptitle("SSDD 数据体检（HBB / 官方划分）", fontsize=16)
    fig.savefig(FIG / "fig02_ssdd_stats.png", dpi=150)
    plt.close(fig)

    # ---------- 图 3：重复图片 + 标注不一致示例 ----------
    pairs = [("000001", "000093"), ("000004", "000632"), ("000006", "000631")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), layout="constrained")
    for j, (a, b) in enumerate(pairs):
        for i, s in enumerate([a, b]):
            ax = axes[i, j]
            im = Image.open(RAW / "images" / "train" / f"{s}.jpg").convert("RGB")
            W, H = im.size
            ax.imshow(im)
            for cx, cy, bw, bh in read_hbb(s):
                x1, y1 = (cx - bw / 2) * W, (cy - bh / 2) * H
                ax.add_patch(Rectangle((x1, y1), bw * W, bh * H, fill=False, ec="#ff4d4d", lw=1.6))
            if i == 0:
                ax.set_title(f"{a}（{mem[s]}）与 {b}（{mem[b]}）\nMD5 完全相同，标注不同", fontsize=10, color="#b22222")
            else:
                ax.set_title(f"{s}.jpg（{mem[s]}）", fontsize=10)
            ax.axis("off")
    fig.suptitle("SSDD 中 MD5 完全相同的图片：标注却不同（评估泄漏隐患）", fontsize=14)
    fig.savefig(FIG / "fig03_ssdd_duplicates.png", dpi=150)
    plt.close(fig)

    # ---------- 文字摘要 ----------
    lines = ["# SSDD 数据体检摘要", ""]
    lines.append(f"- 图像：{stats['n_total_images']} 张，模式 {dict(modes)}，R=G=B 的图 {rgb_equal}/{len(all_stems)}")
    lines.append(f"- 尺寸：宽 {stats['image_width_min']}–{stats['image_width_max']} px（中位 {stats['image_width_median']:.0f}），高 {stats['image_height_min']}–{stats['image_height_max']} px（中位 {stats['image_height_median']:.0f}）")
    lines.append(f"- 框总数（1160 张）：{stats['total_boxes_all1160']}")
    lines.append(f"- 精确重复（MD5）：{stats['duplicate_groups']} 组 / {stats['duplicate_images_involved']} 张；跨 train/val/test 的重复组 {len(cross)} 组（相同图片标注不一致）")
    lines.append("")
    lines.append("| split | 图数 | 框数 | 每图均值 | 中位边长/px | small | medium | large |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for n in ["train", "val", "test_inshore", "test_offshore"]:
        st = split_stats[n]
        lines.append(f"| {n} | {st['n_images']} | {st['n_boxes']} | {st['boxes_per_image_mean']} | {st['box_sqrt_area_px_median']} | {st['small_frac']*100:.1f}% | {st['medium_frac']*100:.1f}% | {st['large_frac']*100:.1f}% |")
    (RES / "eda_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()