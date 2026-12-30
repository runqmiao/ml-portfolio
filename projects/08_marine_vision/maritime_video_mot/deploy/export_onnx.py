#!/usr/bin/env python3
"""把训练好的 YOLO11s 检测模型导出为 ONNX（CPU 导出，避免占用 MPS 统一内存）。

用法（在项目根目录运行）：
    python deploy/export_onnx.py

产出：
    deploy/models/yolo11s_smd_640.onnx
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import onnx
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "results/runs/yolo11s_smd_640/weights/best.pt"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--out", default=str(ROOT / "deploy/models/yolo11s_smd_640.onnx"))
    ap.add_argument("--dynamic", action="store_true", help="导出动态 batch/尺寸（部署不固定输入时用；推理更慢）")
    ap.add_argument("--simplify", action="store_true", help="尝试 onnx-simplifier（本机未装 onnxslim，默认不开启）")
    args = ap.parse_args()

    weights = Path(args.weights)
    if not weights.exists():
        raise FileNotFoundError(weights)

    t0 = time.time()
    model = YOLO(str(weights))
    # 关键：device="cpu" —— 导出只做一次前向图追踪，不需要 MPS
    raw_out = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        device="cpu",
        dynamic=args.dynamic,
        simplify=args.simplify,
    )
    elapsed = time.time() - t0
    raw_path = Path(raw_out)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if raw_path.resolve() != out_path.resolve():
        shutil.copy2(raw_path, out_path)

    # 校验 ONNX 文件结构，并打印部署时真正需要关心的输入/输出形状
    m = onnx.load(str(out_path))
    onnx.checker.check_model(m)
    print(f"导出来源: {weights}")
    print(f"导出耗时: {elapsed:.1f} s")
    print(f"ONNX 文件: {out_path}  ({out_path.stat().st_size / 1e6:.2f} MB)")
    print(f"opset: {[(o.domain or 'ai.onnx', o.version) for o in m.opset_import]}")
    for i in m.graph.input:
        print("input :", i.name, [d.dim_value for d in i.type.tensor_type.shape.dim])
    for o in m.graph.output:
        print("output:", o.name, [d.dim_value for d in o.type.tensor_type.shape.dim])


if __name__ == "__main__":
    main()