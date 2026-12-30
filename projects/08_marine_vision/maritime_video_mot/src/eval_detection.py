#!/usr/bin/env python3
"""SMD 5 类水面目标检测评估（COCO mAP 口径）。

从 YOLO 标签文件构造 COCO GT，在 val / test 上评估总体 AP、每类 AP，
并在 test 上按子集（岸基/船载/近红外）与采集条件（清晰/雾天）分层统计。
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

from smd_utils import PROJECT_ROOT, YOLO_NAMES

DET = PROJECT_ROOT / "data" / "processed" / "detection"


def load_gt(split: str, allowed_stems: set[str] | None = None):
    img_dir = DET / "images" / split
    lbl_dir = DET / "labels" / split
    images, anns = [], []
    img_paths = {}
    aid = 1
    for iid, p in enumerate(sorted(img_dir.glob("*.jpg")), start=1):
        stem = p.name.split("__f")[0]
        if allowed_stems is not None and stem not in allowed_stems:
            continue
        img_paths[iid] = str(p)
        images.append({"id": iid, "file_name": p.name, "width": 960, "height": 540})
        lp = lbl_dir / f"{p.stem}.txt"
        if not lp.exists():
            continue
        for line in lp.read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            c, xc, yc, w, h = int(parts[0]), *map(float, parts[1:])
            bw, bh = w * 960, h * 540
            anns.append(
                {
                    "id": aid,
                    "image_id": iid,
                    "category_id": c + 1,
                    "bbox": [xc * 960 - bw / 2, yc * 540 - bh / 2, bw, bh],
                    "area": bw * bh,
                    "iscrowd": 0,
                }
            )
            aid += 1
    gt = {
        "images": images,
        "annotations": anns,
        "categories": [{"id": i + 1, "name": n} for i, n in enumerate(YOLO_NAMES)],
    }
    return gt, img_paths


def _coco_eval(gt: dict, dets: list[dict]):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(gt, f)
        gt_path = f.name
    coco = COCO(gt_path)
    Path(gt_path).unlink(missing_ok=True)
    if dets:
        coco_dt = coco.loadRes(dets)
    else:
        coco_dt = coco.loadRes(
            [{"image_id": gt["images"][0]["id"], "category_id": 1, "bbox": [1e6, 1e6, 1, 1], "score": 1e-9}]
        )
    e = COCOeval(coco, coco_dt, "bbox")
    with contextlib.redirect_stdout(io.StringIO()):
        e.evaluate()
        e.accumulate()
        e.summarize()
    return coco, e


def eval_metrics(gt: dict, dets: list[dict]) -> dict:
    if not gt["images"]:
        return {}
    coco, e = _coco_eval(gt, dets)
    s = e.stats
    out = {
        "AP50_95": float(s[0]), "AP50": float(s[1]), "AP75": float(s[2]),
        "AP_small": float(s[3]), "AP_medium": float(s[4]), "AP_large": float(s[5]),
        "AR@1": float(s[6]), "AR@10": float(s[7]), "AR@100": float(s[8]),
        "n_images": len(gt["images"]), "n_gt": len(gt["annotations"]), "n_det": len(dets),
    }
    # per-class AP：precision shape [T, R, K, A, M]
    cat_ids = sorted(coco.cats.keys())
    prec = e.eval["precision"]
    per_class = {}
    for k, cid in enumerate(cat_ids):
        p = prec[:, :, k, 0, 2]  # area=all, maxDets=100
        valid = p > -1
        name = coco.cats[cid]["name"]
        n_gt_cls = sum(1 for a in gt["annotations"] if a["category_id"] == cid)
        per_class[name] = {
            "AP50_95": float(p[valid].mean()) if valid.any() else None,
            "AP50": float(p[0][p[0] > -1].mean()) if (p[0] > -1).any() else None,
            "AP75": float(p[5][p[5] > -1].mean()) if (p[5] > -1).any() else None,
            "n_gt": n_gt_cls,
        }
    out["per_class"] = per_class
    return out


def predict(model: YOLO, img_paths: dict[int, str], args) -> list[dict]:
    ids = list(img_paths.keys())
    paths = [img_paths[i] for i in ids]
    results = model.predict(
        source=paths, imgsz=args.imgsz, conf=args.conf, iou=args.nms_iou,
        max_det=args.max_det, device=args.device, verbose=False, stream=True,
        batch=args.batch,
    )
    dets = []
    id_by_path = {Path(p).name: i for i, p in img_paths.items()}
    for r in results:
        iid = id_by_path[Path(r.path).name]
        if r.boxes is None or len(r.boxes) == 0:
            continue
        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), c, cl in zip(xyxy, confs, clss):
            dets.append(
                {
                    "image_id": iid,
                    "category_id": int(cl) + 1,
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(c),
                }
            )
    return dets


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--nms-iou", type=float, default=0.7)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=1, help="推理 batch；MPS 大分辨率下默认 1 防 OOM")
    ap.add_argument("--tag", default="yolo11s_smd_640")
    args = ap.parse_args()

    outdir = PROJECT_ROOT / "results" / f"eval_{args.tag}"
    outdir.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)

    videos = pd.read_csv(PROJECT_ROOT / "results" / "smd_videos.csv")
    stem_meta = {r.video: r for r in videos.itertuples()}

    summary = {
        "weights": str(args.weights), "imgsz": args.imgsz, "conf": args.conf,
        "nms_iou": args.nms_iou, "max_det": args.max_det, "subsets": {},
    }

    for split in ["val", "test"]:
        gt, img_paths = load_gt(split)
        dets = predict(model, img_paths, args)
        (outdir / f"preds_{split}.json").write_text(json.dumps(dets))
        m = eval_metrics(gt, dets)
        summary["subsets"][f"{split}_all"] = m
        print(
            f"== {split}_all  AP50-95={m['AP50_95']:.4f} AP50={m['AP50']:.4f} AP75={m['AP75']:.4f} "
            f"AR100={m['AR@100']:.4f} n_img={m['n_images']} n_gt={m['n_gt']} n_det={m['n_det']}"
        )
        print("   per-class AP50-95:", {k: (None if v["AP50_95"] is None else round(v["AP50_95"], 3)) for k, v in m["per_class"].items()})

        # 类别无关（class-agnostic）口径：把所有类别折叠为 target，衡量“找得到目标”
        # 的定位能力；5 类 mAP 会被长尾与类间混淆拖低，而跟踪评估本身是类别无关的。
        gt_ag = {
            **gt,
            "annotations": [{**a, "category_id": 1} for a in gt["annotations"]],
            "categories": [{"id": 1, "name": "target"}],
        }
        dets_ag = [{**d, "category_id": 1} for d in dets]
        m_ag = eval_metrics(gt_ag, dets_ag)
        summary["subsets"][f"{split}_agnostic"] = m_ag
        print(
            f"== {split}_agnostic  AP50-95={m_ag['AP50_95']:.4f} AP50={m_ag['AP50']:.4f} "
            f"AP75={m_ag['AP75']:.4f} AR100={m_ag['AR@100']:.4f}"
        )

        if split == "test":
            # 从 image id 还原 stem，按子集和条件分层
            id_to_stem = {}
            for im in gt["images"]:
                id_to_stem[im["id"]] = im["file_name"].split("__f")[0]
            keep_ids = set(id_to_stem)
            strata = {}
            for subset in ["VIS_Onshore", "VIS_Onboard", "NIR"]:
                stems = {s for s in set(id_to_stem.values()) if stem_meta[s].subset == subset}
                strata[f"test_{subset}"] = stems
            for cond in ["clear", "haze"]:
                stems = {s for s in set(id_to_stem.values()) if stem_meta[s].condition == cond}
                strata[f"test_{cond}"] = stems
            for tag, stems in strata.items():
                if not stems:
                    continue
                gt_s, _ = load_gt(split, allowed_stems=stems)
                ids_s = {im["id"] for im in gt_s["images"]}
                # 重新映射 image id 连续，避免 COCO 对缺失 id 报错
                remap = {old: new for new, old in enumerate(sorted(ids_s), 1)}
                for im in gt_s["images"]:
                    im["id"] = remap[im["id"]]
                for a in gt_s["annotations"]:
                    a["image_id"] = remap[a["image_id"]]
                dets_s = [
                    {**d, "image_id": remap[d["image_id"]]} for d in dets if d["image_id"] in ids_s
                ]
                ms = eval_metrics(gt_s, dets_s)
                summary["subsets"][tag] = ms
                print(
                    f"== {tag}  AP50-95={ms['AP50_95']:.4f} AP50={ms['AP50']:.4f} "
                    f"n_img={ms['n_images']} n_gt={ms['n_gt']}"
                )

    (outdir / "eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    lines = [
        "| 子集 | 图数 | GT 框 | 预测框 | AP@.5:.95 | AP50 | AP75 | AP_small | AP_medium | AP_large | AR100 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, m in summary["subsets"].items():
        lines.append(
            f"| {tag} | {m['n_images']} | {m['n_gt']} | {m['n_det']} | {m['AP50_95']:.3f} | {m['AP50']:.3f} | "
            f"{m['AP75']:.3f} | {m['AP_small']:.3f} | {m['AP_medium']:.3f} | {m['AP_large']:.3f} | {m['AR@100']:.3f} |"
        )
    test_pc = summary["subsets"]["test_all"]["per_class"]
    lines += [
        "",
        "| 类别 | GT 框 | AP@.5:.95 | AP50 | AP75 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in YOLO_NAMES:
        v = test_pc[name]
        fmt = lambda z: "—" if z is None else f"{z:.3f}"
        lines.append(f"| {name} | {v['n_gt']} | {fmt(v['AP50_95'])} | {fmt(v['AP50'])} | {fmt(v['AP75'])} |")
    (outdir / "eval_summary.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()