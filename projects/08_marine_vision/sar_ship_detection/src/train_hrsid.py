#!/usr/bin/env python3
"""HRSID 微调：从 SSDD 训练好的 YOLO11s 权重出发，在 HRSID train 上继续训练。

与 SSDD 基线的主要差异：
- 初始化权重 = results/runs/yolo11s_ssdd_640/weights/best.pt（已学过 ship 的外观/尺度先验）
- 显式 AdamW + 较小学习率（微调，避免把 SSDD 学到的特征冲掉太快）
- 早停 patience=10，轮数上限 20
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "results/runs/yolo11s_ssdd_640/weights/best.pt"))
    ap.add_argument("--data", default=str(ROOT / "data/processed/hrsid_hbb/hrsid.yaml"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr0", type=float, default=0.0008)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="yolo11s_hrsid_ft_640")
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
        # 与 SSDD 基线保持一致：灰度 SAR 关颜色抖动，允许上下/左右翻转
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
        fliplr=0.5, flipud=0.5, degrees=0.0,
        mosaic=1.0, close_mosaic=5,
        verbose=True,
    )


if __name__ == "__main__":
    main()