#!/usr/bin/env python3
"""SSDD YOLO HBB 基线训练脚本（固定 seed，关闭 HSV 抖动，其余用 Ultralytics 默认增强）。"""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="weights/yolo11s.pt", help="预训练权重或模型 yaml（如 yolo11s.yaml）")
    ap.add_argument("--data", default=str(ROOT / "data/processed/ssdd_hbb/ssdd.yaml"))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="yolo11s_ssdd_640")
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--scratch", action="store_true", help="不加载 COCO 预训练权重")
    ap.add_argument("--amp", action="store_true", help="MPS 默认关 AMP，开了不一定稳定")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        deterministic=True,
        project=str(ROOT / "results" / "runs"),
        name=args.name,
        exist_ok=True,
        pretrained=not args.scratch,
        optimizer="auto",
        patience=args.patience,
        amp=args.amp,
        plots=True,
        # SAR 灰度图：关掉颜色抖动；俯视 SAR 允许上下/左右翻转
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
        fliplr=0.5, flipud=0.5, degrees=0.0,
        mosaic=1.0, close_mosaic=10,
        verbose=True,
    )


if __name__ == "__main__":
    main()