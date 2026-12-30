#!/usr/bin/env python3
"""纯 ONNX Runtime + OpenCV 的 YOLO11s 检测推理与延迟测试（不依赖 Ultralytics 推理）。

用法（项目根目录）：
    PY=python
    $PY deploy/onnx_infer.py \
        --source data/processed/detection/images/test/MVI_1609_VIS__f0120.jpg \
        --conf 0.25 --runs 30 --warmup 5

输出：
    deploy/results/demo_onnx.jpg        # 画框结果
    deploy/results/onnx_benchmark.json  # 延迟统计与检测结果
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "deploy/models/yolo11s_smd_640.onnx"
DEFAULT_SOURCE = ROOT / "data/processed/detection/images/test/MVI_1609_VIS__f0120.jpg"
CLASS_NAMES = ["ferry", "buoy", "vessel", "speed_boat", "small_boat"]
COLORS_BGR = {
    0: (255, 120, 0),    # ferry     蓝
    1: (0, 200, 255),    # buoy      黄
    2: (0, 180, 0),      # vessel    绿
    3: (0, 0, 255),      # speed_boat 红
    4: (255, 0, 255),    # small_boat 品红
}


def letterbox(img: np.ndarray, imgsz: int = 640, color: tuple[int, int, int] = (114, 114, 114)):
    """等比缩放 + 居中 padding（和 YOLO 训练/评估的 letterbox 一致）。

    返回：pad 后的图、缩放比例 r、(pad_x, pad_y)。原图坐标还原：x_orig=(x-pad_x)/r。
    """
    h, w = img.shape[:2]
    r = min(imgsz / h, imgsz / w)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x = (imgsz - new_w) // 2
    pad_y = (imgsz - new_h) // 2
    out = cv2.copyMakeBorder(
        resized, pad_y, imgsz - new_h - pad_y, pad_x, imgsz - new_w - pad_x,
        cv2.BORDER_CONSTANT, value=color,
    )
    return out, r, (pad_x, pad_y)


def preprocess(img: np.ndarray, imgsz: int = 640):
    """BGR HWC uint8 -> RGB NCHW float32 [0,1]，并返回还原坐标需要的 meta。"""
    h, w = img.shape[:2]
    padded, r, (pad_x, pad_y) = letterbox(img, imgsz)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...], dtype=np.float32) / 255.0
    meta = {"orig_shape": (h, w), "ratio": r, "pad": (pad_x, pad_y), "input_size": imgsz}
    return tensor, meta


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> list[int]:
    """按类别做 NMS（boxes 为 xyxy）。用 OpenCV 自带 NMSBoxes，避免再依赖 torchvision。"""
    if len(boxes) == 0:
        return []
    xywh = boxes.copy()
    xywh[:, 2] -= xywh[:, 0]
    xywh[:, 3] -= xywh[:, 1]
    idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), score_threshold=0.0, nms_threshold=iou_thres)
    idx = np.array(idx).reshape(-1)
    return [int(i) for i in idx]


def postprocess(raw: np.ndarray, meta: dict, conf_thres: float = 0.25, iou_thres: float = 0.45):
    """YOLO11 输出 [1, 4+nc, 8400] -> 原图坐标的检测框列表。

    前 4 行是 cx, cy, w, h（letterbox 后的 640 坐标系），后 nc 行是每类分数（无 objectness）。
    """
    pred = raw[0].T  # (8400, 4+nc)
    boxes_xywh = pred[:, :4]
    cls_scores = pred[:, 4:]
    cls_id = cls_scores.argmax(axis=1)
    scores = cls_scores[np.arange(len(pred)), cls_id]

    keep = scores >= conf_thres
    boxes_xywh, scores, cls_id = boxes_xywh[keep], scores[keep], cls_id[keep]
    if len(scores) == 0:
        return []

    # cxcywh -> xyxy（仍在 640 输入坐标系）
    xyxy = np.empty_like(boxes_xywh)
    xyxy[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2
    xyxy[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2
    xyxy[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2
    xyxy[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2

    # 去掉 padding + 缩放回原图
    r = meta["ratio"]
    pad_x, pad_y = meta["pad"]
    xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - pad_x) / r
    xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - pad_y) / r
    h, w = meta["orig_shape"]
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)

    # 按类别分别 NMS（同类别才互相抑制）
    final = []
    for c in np.unique(cls_id):
        m = cls_id == c
        b, s = xyxy[m], scores[m]
        for j in nms_xyxy(b, s, iou_thres):
            final.append({
                "class_id": int(c),
                "name": CLASS_NAMES[int(c)] if int(c) < len(CLASS_NAMES) else str(int(c)),
                "conf": float(s[j]),
                "box": [float(v) for v in b[j]],
            })
    final.sort(key=lambda d: d["conf"], reverse=True)
    return final


class OnnxDetector:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL, conf: float = 0.25,
                 iou: float = 0.45, threads: int = 4):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.conf, self.iou = conf, iou

    def infer(self, img: np.ndarray):
        t0 = time.perf_counter()
        tensor, meta = preprocess(img, 640)
        t1 = time.perf_counter()
        raw = self.session.run([self.output_name], {self.input_name: tensor})[0]
        t2 = time.perf_counter()
        dets = postprocess(raw, meta, self.conf, self.iou)
        t3 = time.perf_counter()
        return dets, {
            "preprocess_ms": (t1 - t0) * 1000,
            "forward_ms": (t2 - t1) * 1000,
            "postprocess_ms": (t3 - t2) * 1000,
            "total_ms": (t3 - t0) * 1000,
        }


def draw_detections(img: np.ndarray, dets: list[dict]) -> np.ndarray:
    out = img.copy()
    for d in dets:
        x1, y1, x2, y2 = [int(round(v)) for v in d["box"]]
        color = COLORS_BGR.get(d["class_id"], (0, 255, 0))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f'{d["name"]} {d["conf"]:.2f}'
        cv2.putText(out, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--source", default=str(DEFAULT_SOURCE))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "deploy/results/demo_onnx.jpg"))
    ap.add_argument("--json-out", default=str(ROOT / "deploy/results/onnx_benchmark.json"))
    args = ap.parse_args()

    img = cv2.imread(args.source)
    if img is None:
        raise FileNotFoundError(args.source)
    det = OnnxDetector(args.model, args.conf, args.iou, args.threads)
    print(f"model: {args.model}")
    print(f"providers: {det.session.get_providers()}  threads={args.threads}")
    print(f"image: {args.source}  shape={img.shape}")

    # 预热：第一次跑会做内存分配/算子选择，不计入延迟统计
    for _ in range(args.warmup):
        det.infer(img)

    times = []
    dets = []
    for _ in range(args.runs):
        dets, tm = det.infer(img)
        times.append(tm)
    arr = {k: np.array([t[k] for t in times]) for k in times[0]}

    def stat(x):
        return {"mean": float(x.mean()), "p50": float(np.percentile(x, 50)), "p90": float(np.percentile(x, 90))}

    summary = {k: stat(v) for k, v in arr.items()}
    summary["fps"] = 1000.0 / summary["total_ms"]["mean"]
    summary["conf"] = args.conf
    summary["iou"] = args.iou
    summary["runs"] = args.runs
    summary["warmup"] = args.warmup
    summary["threads"] = args.threads
    summary["n_det"] = len(dets)
    summary["detections"] = dets[:50]

    print("\n== 延迟（ms, batch=1, ONNX Runtime CPU）==")
    for k in ["preprocess_ms", "forward_ms", "postprocess_ms", "total_ms"]:
        s = summary[k]
        print(f"{k:15s} mean={s['mean']:.2f}  p50={s['p50']:.2f}  p90={s['p90']:.2f}")
    print(f"FPS(吞吐): {summary['fps']:.1f}   检测框数: {len(dets)}")
    print("Top-5:", [(d["name"], round(d["conf"], 3), [round(v) for v in d["box"]]) for d in dets[:5]])

    out_img = draw_detections(img, dets)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, out_img)
    Path(args.json_out).write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print("saved:", args.out, "|", args.json_out)


if __name__ == "__main__":
    main()