#!/usr/bin/env python3
"""S1-IW-2023 内波检测 COCO 口径评估（pycocotools）。

评估官方 val 与 test；test 上额外按“单目标/多目标”“竖条/横条”分难度统计。
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
RAW_IMG = ROOT / "data" / "raw" / "IW_Image"
RAW_ANN = ROOT / "data" / "raw" / "Annotation"


def load_coco(split: str):
    return json.loads((RAW_ANN / f"instances_{split}.json").read_text())


def build_gt(split: str, stems=None):
    d = load_coco(split)
    imgs = [im for im in d["images"] if stems is None or Path(im["file_name"]).stem in stems]
    keep_ids = {im["id"] for im in imgs}
    images = [{"id": im["id"], "file_name": im["file_name"], "width": im["width"], "height": im["height"]}
              for im in imgs]
    annots = []
    aid = 1
    for a in d["annotations"]:
        if a["image_id"] not in keep_ids:
            continue
        annots.append({"id": aid, "image_id": a["image_id"], "category_id": 1,
                       "bbox": a["bbox"], "area": a["bbox"][2] * a["bbox"][3], "iscrowd": 0})
        aid += 1
    gt = {"images": images, "annotations": annots,
          "categories": [{"id": 1, "name": "internal wave"}]}
    return gt


def run_coco(gt: dict, dets: list[dict], iou_thrs=None) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(gt, f)
        gt_path = f.name
    coco = COCO(gt_path)
    Path(gt_path).unlink(missing_ok=True)
    if dets:
        coco_dt = coco.loadRes(dets)
    else:
        # pycocotools 不接受空列表，构造一个远离图像的框
        coco_dt = coco.loadRes([{"image_id": gt["images"][0]["id"], "category_id": 1,
                                 "bbox": [1e6, 1e6, 1, 1], "score": 1e-9}])
    e = COCOeval(coco, coco_dt, "bbox")
    if iou_thrs is not None:
        e.params.iouThrs = np.array(iou_thrs, dtype=float)
    with contextlib.redirect_stdout(io.StringIO()):
        e.evaluate()
        e.accumulate()
        e.summarize()
    s = e.stats
    if iou_thrs is None:
        return {"AP50_95": s[0], "AP50": s[1], "AP75": s[2],
                "AP_small": s[3], "AP_medium": s[4], "AP_large": s[5],
                "AR@1": s[6], "AR@10": s[7], "AR@100": s[8]}
    return {"AP50_small": s[3], "AP50_medium": s[4], "AP50_large": s[5]}


def predict_split(model: YOLO, split: str, args):
    d = load_coco(split)
    imgs = d["images"]
    file_to_id = {im["file_name"]: im["id"] for im in imgs}
    paths = [str(RAW_IMG / im["file_name"]) for im in imgs]
    results = model.predict(source=paths, imgsz=args.imgsz, conf=args.conf, iou=args.nms_iou,
                            max_det=args.max_det, device=args.device, verbose=False, stream=True)
    dets = []
    for r in results:
        iid = file_to_id[Path(r.path).name]
        if r.boxes is None or len(r.boxes) == 0:
            continue
        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), c in zip(xyxy, confs):
            dets.append({"image_id": iid, "category_id": 1,
                         "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                         "score": float(c)})
    return dets


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--nms-iou", type=float, default=0.7)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--tag", default="yolo11s_s1iw_640")
    args = ap.parse_args()

    outdir = ROOT / "results" / f"eval_{args.tag}"
    outdir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    summary = {"weights": str(args.weights), "imgsz": args.imgsz, "conf": args.conf,
               "nms_iou": args.nms_iou, "max_det": args.max_det, "subsets": {}}

    for split in ["val", "test"]:
        dets = predict_split(model, split, args)
        (outdir / f"preds_{split}.json").write_text(json.dumps(dets))
        print(f"{split}: predictions {len(dets)} boxes")
        gt = build_gt(split)
        m = run_coco(gt, dets)
        m.update(run_coco(gt, dets, iou_thrs=[0.5]))
        m.update({"n_images": len(gt["images"]), "n_gt": len(gt["annotations"]), "n_det": len(dets)})
        summary["subsets"][f"{split}_all"] = m
        print(f"== {split}_all  AP50-95={m['AP50_95']:.4f} AP50={m['AP50']:.4f} "
              f"AP75={m['AP75']:.4f} AP_small={m['AP_small']:.4f}")

        if split == "test":
            # 按图片分层：单内波 vs 多内波；竖条主导 vs 横条主导
            d = load_coco(split)
            anns_by_img: dict[int, list[dict]] = {}
            for a in d["annotations"]:
                anns_by_img.setdefault(a["image_id"], []).append(a)
            im_by_id = {im["id"]: im for im in d["images"]}
            strata = {
                "test_single": {Path(im_by_id[i]["file_name"]).stem for i in im_by_id if len(anns_by_img.get(i, [])) == 1},
                "test_multi": {Path(im_by_id[i]["file_name"]).stem for i in im_by_id if len(anns_by_img.get(i, [])) > 1},
                "test_tall": {Path(im_by_id[i]["file_name"]).stem for i in im_by_id
                              if anns_by_img.get(i) and np.mean([a["bbox"][3] > a["bbox"][2] for a in anns_by_img[i]]) > 0.5},
                "test_wide": {Path(im_by_id[i]["file_name"]).stem for i in im_by_id
                              if anns_by_img.get(i) and np.mean([a["bbox"][2] > a["bbox"][3] for a in anns_by_img[i]]) > 0.5},
            }
            for tag, stems in strata.items():
                if not stems:
                    continue
                gt_s = build_gt(split, stems=stems)
                keep_ids = {im["id"] for im in gt_s["images"]}
                dets_s = [x for x in dets if x["image_id"] in keep_ids]
                ms = run_coco(gt_s, dets_s)
                ms.update(run_coco(gt_s, dets_s, iou_thrs=[0.5]))
                ms.update({"n_images": len(gt_s["images"]), "n_gt": len(gt_s["annotations"]), "n_det": len(dets_s)})
                summary["subsets"][tag] = ms
                print(f"== {tag}  AP50-95={ms['AP50_95']:.4f} AP50={ms['AP50']:.4f} n_img={ms['n_images']}")

    (outdir / "eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    lines = ["| 子集 | 图数 | GT 框 | 预测框 | AP@.5:.95 | AP50 | AP75 | AP_small | AP_medium | AP_large | AP50_small |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for tag, m in summary["subsets"].items():
        lines.append(f"| {tag} | {m['n_images']} | {m['n_gt']} | {m['n_det']} | {m['AP50_95']:.3f} | {m['AP50']:.3f} | {m['AP75']:.3f} | {m['AP_small']:.3f} | {m['AP_medium']:.3f} | {m['AP_large']:.3f} | {m['AP50_small']:.3f} |")
    (outdir / "eval_summary.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()