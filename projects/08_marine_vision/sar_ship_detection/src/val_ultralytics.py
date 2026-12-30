#!/usr/bin/env python3
"""调用 Ultralytics 官方 val 生成 PR 曲线 / 混淆矩阵，并保存标准 mAP 指标。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default=str(ROOT / "data/processed/ssdd_hbb/ssdd.yaml"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--name", default="yolo11s_test")
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()

    model = YOLO(args.weights)
    m = model.val(data=args.data, split=args.split, imgsz=args.imgsz, device=args.device,
                  conf=0.001, iou=0.7, plots=True, verbose=True,
                  project=str(ROOT / "results" / "val_ultralytics"), name=args.name, exist_ok=True)
    out = {k: float(v) for k, v in m.results_dict.items()}
    out["maps_per_class"] = [float(x) for x in m.box.maps] if hasattr(m.box, "maps") else []
    outdir = ROOT / "results" / "val_ultralytics" / args.name
    (outdir / "metrics.json").write_text(json.dumps(out, indent=1))
    print("saved:", outdir / "metrics.json")
    print(out)


if __name__ == "__main__":
    main()