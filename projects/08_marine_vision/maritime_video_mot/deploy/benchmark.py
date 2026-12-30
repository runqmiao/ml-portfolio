#!/usr/bin/env python3
"""对比 PyTorch(CPU) 与 ONNX Runtime(CPU) 的检测延迟、原始输出一致性，并画出部署对比图。

用法（项目根目录）：
    python deploy/benchmark.py

输出：
    deploy/results/benchmark_torch_vs_onnx.json
    figures/fig10_onnx_deployment.png
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy"))
from onnx_infer import (  # noqa: E402
    CLASS_NAMES,
    COLORS_BGR,
    DEFAULT_MODEL,
    DEFAULT_SOURCE,
    OnnxDetector,
    draw_detections,
    postprocess,
    preprocess,
)

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Arial Unicode MS", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"

WEIGHTS = ROOT / "results/runs/yolo11s_smd_640/weights/best.pt"


def torch_raw(model, tensor_np: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        out = model(torch.from_numpy(tensor_np))
    if isinstance(out, (list, tuple)):
        out = out[0]
    return out.detach().cpu().numpy()


def bench(fn, img: np.ndarray, warmup: int, runs: int):
    for _ in range(warmup):
        fn(img)
    rows = []
    for _ in range(runs):
        dets, tm = fn(img)
        rows.append(tm)
    arr = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    out = {k: {"mean": float(v.mean()), "p50": float(np.percentile(v, 50)), "p90": float(np.percentile(v, 90))}
           for k, v in arr.items()}
    out["fps"] = 1000.0 / out["total_ms"]["mean"]
    return out, dets


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--torch-weights", default=str(WEIGHTS))
    ap.add_argument("--onnx-model", default=str(DEFAULT_MODEL))
    ap.add_argument("--source", default=str(DEFAULT_SOURCE))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    img = cv2.imread(args.source)
    if img is None:
        raise FileNotFoundError(args.source)
    tensor_np, meta = preprocess(img, 640)
    tensor_for_torch = tensor_np.copy()

    # --- PyTorch CPU ---
    yolo = YOLO(args.torch_weights)
    pt_model = yolo.model.eval().float()

    def pytorch_infer(im):
        t0 = time.perf_counter()
        x, m = preprocess(im, 640)
        t1 = time.perf_counter()
        raw = torch_raw(pt_model, np.ascontiguousarray(x))
        t2 = time.perf_counter()
        dets = postprocess(raw, m, args.conf, args.iou)
        t3 = time.perf_counter()
        return dets, {"preprocess_ms": (t1 - t0) * 1000, "forward_ms": (t2 - t1) * 1000,
                      "postprocess_ms": (t3 - t2) * 1000, "total_ms": (t3 - t0) * 1000}

    pt_sum, pt_dets = bench(pytorch_infer, img, args.warmup, args.runs)

    # --- ONNX Runtime CPU ---
    od = OnnxDetector(args.onnx_model, args.conf, args.iou, args.threads)
    onnx_sum, onnx_dets = bench(od.infer, img, args.warmup, args.runs)

    # --- 原始输出一致性 ---
    raws = {}
    for name, fn in [("pt", lambda: torch_raw(pt_model, np.ascontiguousarray(tensor_for_torch))),
                     ("onnx", lambda: od.session.run([od.output_name], {od.input_name: tensor_for_torch})[0])]:
        r = fn()
        raws[name] = r[0] if r.ndim == 3 else r
    max_diff = float(np.max(np.abs(raws["pt"] - raws["onnx"])))
    mean_diff = float(np.mean(np.abs(raws["pt"] - raws["onnx"])))

    result = {
        "source": str(args.source),
        "conf": args.conf, "iou": args.iou, "runs": args.runs, "warmup": args.warmup, "threads": args.threads,
        "pytorch_cpu": pt_sum,
        "onnx_cpu": onnx_sum,
        "speedup_total": pt_sum["total_ms"]["mean"] / onnx_sum["total_ms"]["mean"],
        "speedup_forward": pt_sum["forward_ms"]["mean"] / onnx_sum["forward_ms"]["mean"],
        "raw_max_abs_diff": max_diff,
        "raw_mean_abs_diff": mean_diff,
        "n_det_pytorch": len(pt_dets),
        "n_det_onnx": len(onnx_dets),
        "onnx_top5": [(d["name"], round(d["conf"], 3)) for d in onnx_dets[:5]],
    }
    outdir = ROOT / "deploy/results"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "benchmark_torch_vs_onnx.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))

    print("== PyTorch CPU ==")
    for k in ["preprocess_ms", "forward_ms", "postprocess_ms", "total_ms"]:
        s = pt_sum[k]; print(f"{k:15s} mean={s['mean']:.2f} ms  p50={s['p50']:.2f}  p90={s['p90']:.2f}")
    print(f"FPS: {pt_sum['fps']:.1f}  dets={len(pt_dets)}")
    print("== ONNX Runtime CPU ==")
    for k in ["preprocess_ms", "forward_ms", "postprocess_ms", "total_ms"]:
        s = onnx_sum[k]; print(f"{k:15s} mean={s['mean']:.2f} ms  p50={s['p50']:.2f}  p90={s['p90']:.2f}")
    print(f"FPS: {onnx_sum['fps']:.1f}  dets={len(onnx_dets)}")
    print(f"forward speedup: {result['speedup_forward']:.2f}x, total speedup: {result['speedup_total']:.2f}x")
    print(f"raw max abs diff: {max_diff:.2e}, mean abs diff: {mean_diff:.2e}")
    print("onnx top5:", result["onnx_top5"])

    # --- 图：左延迟分解，右 ONNX 画框结果 ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained",
                             gridspec_kw={"width_ratios": [1.05, 1.35]})
    ax = axes[0]
    names = ["PyTorch\nCPU", "ONNX Runtime\nCPU"]
    parts = ["preprocess_ms", "forward_ms", "postprocess_ms"]
    part_labels = ["预处理", "前向推理", "后处理"]
    part_colors = ["#9ecae1", "#4C78A8", "#fdae6b"]
    bottoms = np.zeros(2)
    for key, lab, col in zip(parts, part_labels, part_colors):
        vals = np.array([pt_sum[key]["mean"], onnx_sum[key]["mean"]])
        ax.bar(names, vals, bottom=bottoms, color=col, label=lab, width=0.55)
        for i, (v, b) in enumerate(zip(vals, bottoms)):
            if v > 0.8:
                ax.text(i, b + v / 2, f"{v:.1f}", ha="center", va="center", fontsize=8)
        bottoms += vals
    for i, (tot, fps) in enumerate([(pt_sum["total_ms"]["mean"], pt_sum["fps"]),
                                    (onnx_sum["total_ms"]["mean"], onnx_sum["fps"])]):
        ax.text(i, tot + max(bottoms) * 0.02, f"总 {tot:.1f} ms\n{fps:.1f} FPS", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("延迟 (ms / 张, batch=1)")
    ax.set_title("(a) CPU 端到端延迟分解")
    ax.set_ylim(0, max(bottoms) * 1.42)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7, loc="upper center", ncol=3, frameon=False)

    ax = axes[1]
    vis = draw_detections(img, onnx_dets)
    ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    ax.set_title(f"(b) ONNX Runtime 推理结果（conf={args.conf}，{len(onnx_dets)} 框）")
    ax.axis("off")

    fig.suptitle("YOLO11s SMD 检测：ONNX 导出与 CPU 推理延迟", fontsize=13)
    fig_path = ROOT / "figures/fig10_onnx_deployment.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)
    print("saved:", fig_path)


if __name__ == "__main__":
    main()