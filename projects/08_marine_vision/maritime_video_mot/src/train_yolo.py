#!/usr/bin/env python3
"""SMD 5 类水面目标检测：YOLO11s 微调训练。

用法：
    python src/train_yolo.py --epochs 25 --name yolo11s_smd_640
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "weights/yolo11s.pt"))
    ap.add_argument("--data", default=str(ROOT / "data/processed/detection/data.yaml"))
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="yolo11s_smd_640")
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--lr0", type=float, default=0.001)
    ap.add_argument("--lrf", type=float, default=0.01)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--close-mosaic", type=int, default=5)
    ap.add_argument("--mosaic", type=float, default=1.0, help="mosaic 概率；续训关闭 mosaic 时传 0.0")
    ap.add_argument("--amp", action="store_true", help="MPS 默认关 AMP")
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
        pretrained=True,
        optimizer="AdamW",
        lr0=args.lr0,
        lrf=args.lrf,
        warmup_epochs=args.warmup_epochs,
        patience=args.patience,
        amp=args.amp,
        plots=True,
        # 海面场景：不做上下翻转（船会倒置），水平翻转 + 温和颜色扰动
        hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
        fliplr=0.5, flipud=0.0, degrees=0.0,
        mosaic=args.mosaic, close_mosaic=args.close_mosaic,
        verbose=True,
    )


if __name__ == "__main__":
    main()