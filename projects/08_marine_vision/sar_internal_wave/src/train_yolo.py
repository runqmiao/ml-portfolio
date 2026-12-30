#!/usr/bin/env python3
"""S1-IW-2023 内波检测 YOLO11s 基线训练（固定 seed，关闭 HSV 抖动）。"""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "weights/yolo11s.pt"))
    ap.add_argument("--data", default=str(ROOT / "data/processed/s1iw_yolo/s1iw.yaml"))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="yolo11s_s1iw_640")
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--lr0", type=float, default=None, help="覆盖 optimizer=auto 的学习率（续训建议 8e-4）")
    ap.add_argument("--lrf", type=float, default=None)
    ap.add_argument("--warmup-epochs", type=float, default=None)
    ap.add_argument("--close-mosaic", type=int, default=10)
    ap.add_argument("--scratch", action="store_true", help="不加载 COCO 预训练权重")
    ap.add_argument("--amp", action="store_true", help="MPS 默认关 AMP")
    args = ap.parse_args()

    model = YOLO(args.model)
    extra = {}
    optimizer = "auto"
    if args.lr0 is not None:
        # optimizer=auto 会忽略 lr0（AdamW 强制 0.002）；显式给 lr0 时必须指定优化器
        optimizer = "AdamW"
        extra["lr0"] = args.lr0
    if args.lrf is not None:
        extra["lrf"] = args.lrf
    if args.warmup_epochs is not None:
        extra["warmup_epochs"] = args.warmup_epochs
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
        optimizer=optimizer,
        patience=args.patience,
        amp=args.amp,
        plots=True,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
        fliplr=0.5, flipud=0.5, degrees=0.0,
        mosaic=1.0, close_mosaic=args.close_mosaic,
        verbose=True,
        **extra,
    )


if __name__ == "__main__":
    main()