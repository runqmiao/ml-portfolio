#!/usr/bin/env python3
"""用 COCO 口径（pycocotools）评估 YOLO 在 SSDD 测试集上的检测指标。

除了全量 232 张，还输出：
- 近岸 test_inshore (46) / 远海 test_offshore (186) 子集
- 去掉与 train/val 存在 MD5 重复图后的“干净测试集” test_nodup
- 每个子集：AP@[.5:.95]、AP50、AP75、AP_small、AP_medium、AP_large、AP50_small 等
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
PROC = ROOT / "data" / "processed" / "ssdd_hbb"


def build_gt(stems, img_dir, lbl_dir):
    images, annots = [], []
    ann_id = 1
    for i, s in enumerate(sorted(stems), 1):
        with Image.open(img_dir / f"{s}.jpg") as im:
            W, H = im.size
        images.append({"id": i, "file_name": f"{s}.jpg", "width": W, "height": H})
        for line in (lbl_dir / f"{s}.txt").read_text().splitlines():
            p = line.split()
            if len(p) != 5:
                continue
            cx, cy, bw, bh = map(float, p[1:])
            x = min(max((cx - bw / 2) * W, 0), W)
            y = min(max((cy - bh / 2) * H, 0), H)
            w = min(bw * W, W - x)
            h = min(bh * H, H - y)
            if w <= 0 or h <= 0:
                continue
            annots.append({"id": ann_id, "image_id": i, "category_id": 1,
                           "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0})
            ann_id += 1
    gt = {"images": images, "annotations": annots,
          "categories": [{"id": 1, "name": "ship"}]}
    return gt, {s: i for i, s in enumerate(sorted(stems), 1)}


def _run(gt: dict, dets: list[dict], iou_thrs=None) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(gt, f)
        gt_path = f.name
    coco = COCO(gt_path)
    Path(gt_path).unlink(missing_ok=True)
    coco_dt = coco.loadRes(dets if dets else [])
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
    # 只有 IoU=0.5 一行时的面积分项
    return {"AP50_small": s[3], "AP50_medium": s[4], "AP50_large": s[5]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--nms-iou", type=float, default=0.7)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--tag", default="yolo11s_test")
    ap.add_argument("--exclude-dups", action="store_true", default=True)
    args = ap.parse_args()

    outdir = ROOT / "results" / f"eval_{args.tag}"
    outdir.mkdir(parents=True, exist_ok=True)

    splits = json.loads((PROC / "splits.json").read_text())["splits"]
    test_stems = sorted(splits["test"])
    img_dir = PROC / "images" / "test"
    lbl_dir = PROC / "labels" / "test"

    # 1) GT（全量 test）与预测
    gt_full, stem2id = build_gt(test_stems, img_dir, lbl_dir)
    model = YOLO(args.weights)
    paths = [str(img_dir / f"{s}.jpg") for s in test_stems]
    results = model.predict(source=paths, imgsz=args.imgsz, conf=args.conf, iou=args.nms_iou,
                            max_det=args.max_det, device=args.device, verbose=False, stream=True)
    dets = []
    for r in results:
        stem = Path(r.path).stem
        iid = stem2id[stem]
        if r.boxes is None or len(r.boxes) == 0:
            continue
        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), c in zip(xyxy, confs):
            dets.append({"image_id": iid, "category_id": 1,
                         "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                         "score": float(c)})
    (outdir / "preds_test.json").write_text(json.dumps(dets))
    print(f"predictions on {len(test_stems)} images: {len(dets)} boxes")

    # 2) 子集定义（按 stem 重新构造 GT 和重映射预测）
    dup_groups = json.loads((PROC / "splits.json").read_text())["duplicate_groups"]
    mem = {s: k for k in ["train", "val", "test"] for s in splits[k]}
    dup_test = {s for g in dup_groups.values() for s in g
                if mem.get(s) == "test" and len({mem[x] for x in g}) > 1}
    subsets = {
        "test_all": test_stems,
        "test_inshore": sorted(splits["test_inshore"]),
        "test_offshore": sorted(splits["test_offshore"]),
    }
    if args.exclude_dups:
        subsets["test_nodup"] = [s for s in test_stems if s not in dup_test]

    # 把全量预测按 stem 索引，便于给子集重映射 image_id
    stem2id_full = stem2id
    id2stem_full = {v: k for k, v in stem2id_full.items()}
    det_by_stem: dict[str, list[dict]] = {}
    for d in dets:
        det_by_stem.setdefault(id2stem_full[d["image_id"]], []).append(d)

    summary = {"weights": str(args.weights), "imgsz": args.imgsz, "conf": args.conf,
               "nms_iou": args.nms_iou, "max_det": args.max_det,
               "dup_test_stems": sorted(dup_test), "subsets": {}}

    for tag, stems in subsets.items():
        gt, s2i = build_gt(stems, img_dir, lbl_dir)
        sub_dets = []
        for s in stems:
            for d in det_by_stem.get(s, []):
                nd = dict(d)
                nd["image_id"] = s2i[s]
                sub_dets.append(nd)
        m = _run(gt, sub_dets)
        m.update(_run(gt, sub_dets, iou_thrs=[0.5]))
        m["n_images"] = len(stems)
        m["n_gt"] = len(gt["annotations"])
        m["n_det"] = len(sub_dets)
        summary["subsets"][tag] = m
        print(f"\n== {tag} (n_img={len(stems)}, n_gt={len(gt['annotations'])}, n_det={len(sub_dets)})")
        print("   AP50-95={AP50_95:.4f} AP50={AP50:.4f} AP75={AP75:.4f} AP_s={AP_small:.4f} AP_m={AP_medium:.4f} AP_l={AP_large:.4f} AP50_s={AP50_small:.4f}".format(**m))

    (outdir / "eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    lines = ["| 子集 | 图数 | GT 框 | 预测框 | AP@.5:.95 | AP50 | AP75 | AP_small | AP_medium | AP_large | AP50_small |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for tag, m in summary["subsets"].items():
        lines.append(f"| {tag} | {m['n_images']} | {m['n_gt']} | {m['n_det']} | {m['AP50_95']:.3f} | {m['AP50']:.3f} | {m['AP75']:.3f} | {m['AP_small']:.3f} | {m['AP_medium']:.3f} | {m['AP_large']:.3f} | {m['AP50_small']:.3f} |")
    (outdir / "eval_summary.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()