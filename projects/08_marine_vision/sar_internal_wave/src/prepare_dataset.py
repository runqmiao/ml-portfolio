#!/usr/bin/env python3
"""把 S1-IW-2023 的 COCO 标注转换为 YOLO HBB 格式（官方 train/val/test 划分）。"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_IMG = ROOT / "data" / "raw" / "IW_Image"
RAW_ANN = ROOT / "data" / "raw" / "Annotation"
OUT = ROOT / "data" / "processed" / "s1iw_yolo"

SPLITS = ["train", "val", "test"]


def main() -> None:
    for sub in ["images/train", "images/val", "images/test", "labels/train", "labels/val", "labels/test"]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    summary = {}
    splits_out = {}
    for split in SPLITS:
        d = json.loads((RAW_ANN / f"instances_{split}.json").read_text())
        cat_id_to_cls = {c["id"]: i for i, c in enumerate(d["categories"])}
        imgs = {im["id"]: im for im in d["images"]}
        labels_by_img: dict[int, list[str]] = {im_id: [] for im_id in imgs}
        for a in d["annotations"]:
            im = imgs[a["image_id"]]
            W, H = im["width"], im["height"]
            x, y, w, h = a["bbox"]
            x1 = max(0.0, x)
            y1 = max(0.0, y)
            x2 = min(float(W), x + w)
            y2 = min(float(H), y + h)
            if x2 <= x1 or y2 <= y1:
                continue
            cx = (x1 + x2) / 2 / W
            cy = (y1 + y2) / 2 / H
            bw = (x2 - x1) / W
            bh = (y2 - y1) / H
            cls = cat_id_to_cls[a["category_id"]]
            labels_by_img[a["image_id"]].append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        names = []
        for im_id, im in imgs.items():
            src = RAW_IMG / im["file_name"]
            dst_img = OUT / "images" / split / im["file_name"]
            if dst_img.exists() or dst_img.is_symlink():
                dst_img.unlink()
            os.symlink(src, dst_img)
            dst_lbl = OUT / "labels" / split / (Path(im["file_name"]).stem + ".txt")
            dst_lbl.write_text("\n".join(labels_by_img[im_id]) + ("\n" if labels_by_img[im_id] else ""))
            names.append(Path(im["file_name"]).stem)

        n_boxes = sum(len(v) for v in labels_by_img.values())
        summary[split] = {"n_images": len(imgs), "n_boxes": n_boxes}
        splits_out[split] = sorted(names)
        print(split, summary[split])

    names = {i: c["name"] for i, c in enumerate(json.loads((RAW_ANN / "instances_train.json").read_text())["categories"])}
    yaml_text = (
        f"path: {OUT}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        + "\n".join(f"  {i}: {n}" for i, n in names.items())
        + "\n"
    )
    (OUT / "s1iw.yaml").write_text(yaml_text)
    (OUT / "splits.json").write_text(json.dumps({"splits": splits_out, "summary": summary, "names": names}, indent=2))
    (OUT / "stats.json").write_text(json.dumps(summary, indent=2))
    print(yaml_text)


if __name__ == "__main__":
    main()