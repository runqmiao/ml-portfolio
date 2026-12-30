#!/usr/bin/env python3
"""HRSID 跨数据集评估（零样本 / 微调后权重通用）。

HRSID 目录：data/raw/HRSID/images/<split>/*.jpg, labels/<split>/*.txt
labels 为 YOLO HBB 5 列（类别恒为 0 → 映射为 ship=1）。
输出：results/eval_<tag>/eval_summary.json、eval_summary.md、preds_<split>.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO

from eval_coco import _run, build_gt

ROOT = Path(__file__).resolve().parents[1]
HRSID = ROOT / "data" / "raw" / "HRSID"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--nms-iou", type=float, default=0.7)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--tag", default="yolo11s_hrsid_zeroshot")
    args = ap.parse_args()

    outdir = ROOT / "results" / f"eval_{args.tag}"
    outdir.mkdir(parents=True, exist_ok=True)
    img_dir = HRSID / "images" / args.split
    lbl_dir = HRSID / "labels" / args.split
    stems = sorted(p.stem for p in img_dir.glob("*.jpg"))
    print(f"HRSID {args.split}: {len(stems)} images")

    gt, stem2id = build_gt(stems, img_dir, lbl_dir)
    print(f"GT boxes: {len(gt['annotations'])}")

    model = YOLO(args.weights)
    dets, n_no_box = [], 0
    # 分批预测：1121 张一次传入会在 MPS 预热阶段出现大 buffer 分配失败，分块更稳
    chunk = 64
    for i in range(0, len(stems), chunk):
        part = stems[i:i + chunk]
        results = model.predict(source=[str(img_dir / f"{s}.jpg") for s in part],
                                imgsz=args.imgsz, conf=args.conf, iou=args.nms_iou,
                                max_det=args.max_det, device=args.device, verbose=False)
        for r in results:
            iid = stem2id[Path(r.path).stem]
            if r.boxes is None or len(r.boxes) == 0:
                n_no_box += 1
                continue
            xyxy = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), c in zip(xyxy, confs):
                dets.append({"image_id": iid, "category_id": 1,
                             "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                             "score": float(c)})
        print(f"  {i + len(part)}/{len(stems)} images, dets={len(dets)}", flush=True)
        if args.device.startswith("mps"):
            import torch
            torch.mps.empty_cache()
    (outdir / f"preds_{args.split}.json").write_text(json.dumps(dets))
    print(f"predictions: {len(dets)} boxes, {n_no_box} images with 0 det @conf={args.conf}")

    m = _run(gt, dets)
    m.update(_run(gt, dets, iou_thrs=[0.5]))
    m["n_images"] = len(stems)
    m["n_gt"] = len(gt["annotations"])
    m["n_det"] = len(dets)
    m["images_no_det"] = n_no_box
    summary = {"weights": str(args.weights), "dataset": "HRSID", "split": args.split,
               "imgsz": args.imgsz, "conf": args.conf, "nms_iou": args.nms_iou,
               "max_det": args.max_det, "metrics": m}
    (outdir / "eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"\n== HRSID_{args.split} (n_img={m['n_images']}, n_gt={m['n_gt']}, n_det={m['n_det']})")
    print("   AP50-95={AP50_95:.4f} AP50={AP50:.4f} AP75={AP75:.4f} AP_s={AP_small:.4f} AP_m={AP_medium:.4f} AP_l={AP_large:.4f} AP50_s={AP50_small:.4f}".format(**m))
    lines = ["| 数据集 | 图数 | GT 框 | 预测框 | AP@.5:.95 | AP50 | AP75 | AP_small | AP_medium | AP_large | AP50_small |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
             f"| HRSID_{args.split} | {m['n_images']} | {m['n_gt']} | {m['n_det']} | {m['AP50_95']:.3f} | {m['AP50']:.3f} | {m['AP75']:.3f} | {m['AP_small']:.3f} | {m['AP_medium']:.3f} | {m['AP_large']:.3f} | {m['AP50_small']:.3f} |"]
    (outdir / "eval_summary.md").write_text("\n".join(lines) + "\n")
    print("\n" + lines[-1])


if __name__ == "__main__":
    main()