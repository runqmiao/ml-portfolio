#!/usr/bin/env python3
"""SAR 船舶检测推理 demo：对单张图或目录批量预测，保存带框图和 JSON。

示例：
  python src/demo_inference.py \
      --weights results/runs/yolo11s_hrsid_ft_640/weights/best.pt \
      --source data/raw/HRSID/images/test/P0114_3600_4400_7200_8000.jpg \
      --conf 0.25 --out results/demo_inference
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True, help="单张图片或图片目录")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default=str(ROOT / "results" / "demo_inference"))
    args = ap.parse_args()

    src = Path(args.source)
    paths = sorted(src.glob("*.jpg")) if src.is_dir() else [src]
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    results = model.predict(source=[str(p) for p in paths], conf=args.conf, imgsz=args.imgsz,
                            iou=0.7, max_det=300, device=args.device, verbose=False)
    summary = {}
    for r in results:
        stem = Path(r.path).stem
        boxes = []
        if r.boxes is not None:
            for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                boxes.append({"xyxy": [round(float(v), 1) for v in (x1, y1, x2, y2)],
                              "conf": round(float(c), 3)})
        r.save(filename=str(outdir / f"{stem}_pred.jpg"))
        summary[stem] = boxes
        print(f"{stem}: {len(boxes)} boxes -> {outdir / (stem + '_pred.jpg')}")
    (outdir / "predictions.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()