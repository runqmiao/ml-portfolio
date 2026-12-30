#!/usr/bin/env python3
"""SSDD+HRSID 混合训练：从 SSDD best.pt 出发，在混合 train(4734) 上继续训练。

与 HRSID 微调（train_hrsid.py）保持完全相同的超参，唯一变量是训练数据 = SSDD train ∪ HRSID train，
用来检验“混合训练能否同时保住 SSDD 与 HRSID 两个域的精度”。
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "results/runs/yolo11s_ssdd_640/weights/best.pt"))
    ap.add_argument("--data", default=str(ROOT / "data/processed/mixed_hbb/mixed.yaml"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr0", type=float, default=0.0008)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="yolo11s_mixed_640")
    ap.add_argument("--patience", type=int, default=10)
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
        lrf=0.05,
        warmup_epochs=1.0,
        cos_lr=True,
        patience=args.patience,
        amp=False,
        plots=True,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
        fliplr=0.5, flipud=0.5, degrees=0.0,
        mosaic=1.0, close_mosaic=5,
        verbose=True,
    )


if __name__ == "__main__":
    main()