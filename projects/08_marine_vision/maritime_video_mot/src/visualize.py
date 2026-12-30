#!/usr/bin/env python3
"""SMD 项目图表：训练曲线、检测样例、检测指标、阈值分析、跟踪对比与 MOT 指标、演示视频。

运行前提：已完成检测训练（results/runs/yolo11s_smd_640）与跟踪评估（results/tracking_eval.json）。
用法：
    python src/visualize.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO

from eval_detection import load_gt
from smd_utils import (
    COLORS_HEX,
    PROJECT_ROOT,
    YOLO_NAMES,
    YOLO_NAMES_ZH,
    class_color_bgr,
    draw_box,
)
from track_and_eval import iou_xywh, load_gt as load_track_gt

FIG = PROJECT_ROOT / "figures"
RES = PROJECT_ROOT / "results"
FIG.mkdir(exist_ok=True)
DET = PROJECT_ROOT / "data" / "processed" / "detection"

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Arial Unicode MS", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"


def plot_training(run_dir: Path) -> None:
    df = pd.read_csv(run_dir / "results.csv")
    df.columns = [c.strip() for c in df.columns]
    ep = df["epoch"].astype(int)
    best_row = df.loc[df["metrics/mAP50-95(B)"].idxmax()]
    best_ep = int(best_row["epoch"])

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), layout="constrained")
    ax = axes[0, 0]
    for col, lab in [("train/box_loss", "box"), ("train/cls_loss", "cls"), ("train/dfl_loss", "dfl")]:
        if col in df:
            ax.plot(ep, df[col], label=lab)
    ax.set_title("(a) 训练损失")
    ax.set_xlabel("epoch")
    ax.legend()
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    for col, lab in [("val/box_loss", "val box"), ("val/cls_loss", "val cls"), ("val/dfl_loss", "val dfl")]:
        if col in df:
            ax.plot(ep, df[col], label=lab)
    ax.axvline(best_ep, color="gray", ls="--", lw=1, label=f"best epoch {best_ep}")
    ax.set_title("(b) 验证损失")
    ax.set_xlabel("epoch")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    ax.plot(ep, df["metrics/mAP50(B)"], marker="o", ms=3, label="mAP50")
    ax.plot(ep, df["metrics/mAP50-95(B)"], marker="s", ms=3, label="mAP50-95")
    ax.axvline(best_ep, color="gray", ls="--", lw=1)
    ax.set_title(f"(c) 验证集 mAP（best epoch {best_ep}，mAP50-95={best_row['metrics/mAP50-95(B)']:.4f}）")
    ax.set_xlabel("epoch")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    ax.plot(ep, df["metrics/precision(B)"], marker="o", ms=3, label="precision")
    ax.plot(ep, df["metrics/recall(B)"], marker="s", ms=3, label="recall")
    ax.axvline(best_ep, color="gray", ls="--", lw=1)
    ax.set_title("(d) 验证集 Precision / Recall")
    ax.set_xlabel("epoch")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(alpha=0.25)

    fig.suptitle("SMD 5 类水面目标检测：YOLO11s 训练曲线", fontsize=15)
    out = FIG / "fig03_smd_training_curves.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def threshold_analysis(preds: list[dict], gt: dict) -> dict:
    cats = {c["id"]: c["name"] for c in gt["categories"]}
    by_img_gt: dict[int, list[dict]] = {}
    for a in gt["annotations"]:
        by_img_gt.setdefault(a["image_id"], []).append(a)
    by_img_pred: dict[int, list[dict]] = {}
    for d in preds:
        by_img_pred.setdefault(d["image_id"], []).append(d)

    thresholds = [round(x, 2) for x in np.arange(0.05, 0.91, 0.05)]
    micro = []
    for t in thresholds:
        tp = fp = fn = 0
        for iid, glist in by_img_gt.items():
            plist = [p for p in by_img_pred.get(iid, []) if p["score"] >= t]
            for cid in cats:
                gs = [g for g in glist if g["category_id"] == cid]
                ps = sorted([p for p in plist if p["category_id"] == cid], key=lambda x: -x["score"])
                used = set()
                for p in ps:
                    best_i, best_iou = -1, 0.0
                    for i, g in enumerate(gs):
                        if i in used:
                            continue
                        # 归一化 bbox xyxy 后算 IoU
                        gb = g["bbox"]; pb = p["bbox"]
                        gxyxy = (gb[0], gb[1], gb[0] + gb[2], gb[1] + gb[3])
                        pxyxy = (pb[0], pb[1], pb[0] + pb[2], pb[1] + pb[3])
                        ix1, iy1 = max(gxyxy[0], pxyxy[0]), max(gxyxy[1], pxyxy[1])
                        ix2, iy2 = min(gxyxy[2], pxyxy[2]), min(gxyxy[3], pxyxy[3])
                        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                        union = gb[2] * gb[3] + pb[2] * pb[3] - inter
                        iou = inter / union if union > 0 else 0.0
                        if iou > best_iou:
                            best_i, best_iou = i, iou
                    if best_i >= 0 and best_iou >= 0.5:
                        used.add(best_i); tp += 1
                    else:
                        fp += 1
                fn += max(0, len(gs) - len(used))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        micro.append({"conf": t, "tp": tp, "fp": fp, "fn": fn,
                      "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)})
    best = max(micro, key=lambda r: r["f1"])
    return {"micro": micro, "best_f1": best}


def plot_threshold(th: dict) -> None:
    df = pd.DataFrame(th["micro"])
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.plot(df["conf"], df["precision"], marker="o", ms=3, label="Precision")
    ax.plot(df["conf"], df["recall"], marker="s", ms=3, label="Recall")
    ax.plot(df["conf"], df["f1"], marker="^", ms=3, lw=2.2, label="F1")
    b = th["best_f1"]
    ax.axvline(b["conf"], color="red", ls="--", lw=1.2,
               label=f"best F1={b['f1']:.3f} @ conf={b['conf']:.2f}")
    ax.scatter([b["conf"]], [b["f1"]], color="red", zorder=5)
    ax.set_xlabel("conf 阈值")
    ax.set_ylabel("指标")
    ax.set_title("SMD test 检测阈值扫描（类别相关，IoU=0.5 贪心匹配）")
    ax.set_ylim(0, 1.02)
    ax.legend()
    ax.grid(alpha=0.25)
    out = FIG / "fig08_smd_threshold_analysis.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def plot_detection_metrics(eval_json: Path) -> None:
    d = json.loads(eval_json.read_text())
    subs = d["subsets"]
    strata = [k for k in ["test_all", "test_agnostic", "test_VIS_Onshore", "test_VIS_Onboard", "test_NIR", "test_clear", "test_haze"] if k in subs]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), layout="constrained")
    ax = axes[0]
    x = np.arange(len(strata))
    w = 0.36
    ap = [subs[k]["AP50_95"] for k in strata]
    ap50 = [subs[k]["AP50"] for k in strata]
    ax.bar(x - w / 2, ap, w, label="AP50-95", color="#2b6cb0")
    ax.bar(x + w / 2, ap50, w, label="AP50", color="#63b3ed")
    for i, (a, b) in enumerate(zip(ap, ap50)):
        ax.text(i - w / 2, a + 0.015, f"{a:.2f}", ha="center", fontsize=7.5)
        ax.text(i + w / 2, b + 0.015, f"{b:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x, [k.replace("test_agnostic", "agnostic(不分品类)").replace("test_", "") for k in strata], rotation=18, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("AP")
    ax.set_title("(a) test 总体与分层 AP")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    pc = subs["test_all"]["per_class"]
    names = YOLO_NAMES
    y = np.arange(len(names))
    v1 = [pc[n]["AP50_95"] or 0 for n in names]
    v2 = [pc[n]["AP50"] or 0 for n in names]
    ax.barh(y + 0.18, v1, 0.36, label="AP50-95", color="#dd6b20")
    ax.barh(y - 0.18, v2, 0.36, label="AP50", color="#f6ad55")
    for i, n in enumerate(names):
        ax.text(max(v1[i], v2[i]) + 0.015, i, f"GT={pc[n]['n_gt']}", va="center", fontsize=7.5)
    ax.set_yticks(y, [f"{n}（{YOLO_NAMES_ZH[n]}）" for n in names])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("AP")
    ax.set_title("(b) test 各类别 AP")
    ax.legend(fontsize=9)
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle("SMD 检测评估：YOLO11s（COCO 口径）", fontsize=15)
    out = FIG / "fig05_smd_detection_metrics.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def plot_predictions(weights: str, conf: float = 0.25) -> None:
    # 从 test 集中按 子集×条件 选 6 张有代表性的图
    meta = pd.read_csv(PROJECT_ROOT / "results" / "smd_videos.csv")
    meta = meta.set_index("video")
    gt, img_paths = load_gt("test")
    id2file = {im["id"]: im["file_name"] for im in gt["images"]}
    n_gt = {}
    for a in gt["annotations"]:
        n_gt[a["image_id"]] = n_gt.get(a["image_id"], 0) + 1
    picks, used = [], set()
    wanted = [
        ("VIS_Onshore", "clear"), ("VIS_Onshore", "haze"), ("VIS_Onboard", "clear"),
        ("NIR", "clear"), ("NIR", "haze"), ("VIS_Onshore", "clear"),
    ]
    for subset, cond in wanted:
        best = None
        for iid, fn in id2file.items():
            stem = fn.split("__f")[0]
            if fn in used or stem not in meta.index:
                continue
            r = meta.loc[stem]
            if r["subset"] == subset and r["condition"] == cond and n_gt.get(iid, 0) >= 2:
                score = n_gt[iid]
                if best is None or score > best[0]:
                    best = (score, iid)
        if best is not None:
            used.add(id2file[best[1]])
            picks.append((id2file[best[1]], best[1]))
    if len(picks) < 6:
        for iid, fn in id2file.items():
            if fn not in used:
                used.add(fn); picks.append((fn, iid))
            if len(picks) >= 6:
                break

    model = YOLO(weights)
    paths = [img_paths[iid] for _, iid in picks]
    results = model.predict(source=paths, imgsz=640, conf=conf, iou=0.5, device="mps", verbose=False)
    fig, axes = plt.subplots(3, 2, figsize=(14, 12), layout="constrained")
    for ax, (fn, iid), r in zip(axes.ravel(), picks, results):
        img = cv2.imread(r.path)
        # GT：白色细框
        for a in [a for a in gt["annotations"] if a["image_id"] == iid]:
            x, y, w, h = a["bbox"]
            cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), (255, 255, 255), 1)
        # 预测：类别色 + 标签
        if r.boxes is not None and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            clss = r.boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), c, cl in zip(xyxy, confs, clss):
                draw_box(img, [x1, y1, x2 - x1, y2 - y1], cl, f"{YOLO_NAMES[cl]} {c:.2f}", thickness=2, font_scale=0.5)
        ax.imshow(img[:, :, ::-1])
        stem = fn.split("__f")[0]
        frame_txt = fn.split("__")[1].replace(".jpg", "")
        sub = meta.loc[stem, "subset"]
        ax.set_title(f"{sub} | {stem} {frame_txt} | GT={n_gt.get(iid,0)} Pred={0 if r.boxes is None else len(r.boxes)}", fontsize=10)
        ax.axis("off")
    fig.suptitle(f"SMD test 检测样例（conf={conf}；白细框=GT，彩色框=预测）", fontsize=15)
    out = FIG / "fig04_smd_test_predictions.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def plot_tracking_comparison(seq_name: str = "MVI_1609_VIS") -> None:
    gt = load_track_gt(PROJECT_ROOT / "data/processed/tracking/test" / seq_name)
    bt = json.loads((RES / "tracking_bytetrack_preds.json").read_text()).get(seq_name, {})
    bs = json.loads((RES / "tracking_botsort_preds.json").read_text()).get(seq_name, {})
    seq_dir = PROJECT_ROOT / "data/processed/tracking/test" / seq_name
    n_frames = len(list((seq_dir / "img1").glob("*.jpg")))
    frames = [max(1, int(n_frames * f)) for f in [0.2, 0.5, 0.8]]

    def color_for_id(tid: int):
        hexv = COLORS_HEX[(tid * 3 + 2) % len(COLORS_HEX)].lstrip("#")
        r, g, b = (int(hexv[i:i + 2], 16) for i in (0, 2, 4))
        return (b, g, r)

    def draw_items(img, items, label_fn, thickness=2):
        for it in items:
            x, y, w, h = it["box"]
            color = color_for_id(it["id"])
            cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), color, thickness)
            lab = label_fn(it)
            (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            y0 = max(0, int(y) - th - 5)
            cv2.rectangle(img, (int(x), y0), (int(x) + tw + 4, int(y)), color, -1)
            cv2.putText(img, lab, (int(x) + 2, int(y) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    rows = [("GT (TrackGT)", lambda fr: [{"id": g["id"], "box": g["box"], "cls": g["cls"]} for g in gt.get(fr, [])], lambda it: f"ID{it['id']} {YOLO_NAMES[it['cls']]}"),
            ("ByteTrack", lambda fr: bt.get(str(fr), []), lambda it: f"ID{it['id']} {YOLO_NAMES[it['cls']]} {it['conf']:.2f}"),
            ("BoT-SORT", lambda fr: bs.get(str(fr), []), lambda it: f"ID{it['id']} {YOLO_NAMES[it['cls']]} {it['conf']:.2f}")]
    fig, axes = plt.subplots(3, 3, figsize=(17, 10.5), layout="constrained")
    for col, fr in enumerate(frames):
        img0 = cv2.imread(str(seq_dir / "img1" / f"{fr:06d}.jpg"))
        for row, (name, getter, labfn) in enumerate(rows):
            img = img0.copy()
            items = getter(fr)
            if row == 0:
                # GT 用类别色，不按 ID 配色，便于与预测区分
                for it in items:
                    draw_box(img, it["box"], it["cls"], f"GT ID{it['id']} {YOLO_NAMES[it['cls']]}", thickness=2, font_scale=0.5)
            else:
                draw_items(img, items, labfn)
            ax = axes[row, col]
            ax.imshow(img[:, :, ::-1])
            if row == 0:
                ax.set_title(f"{name}  |  frame {fr}", fontsize=11)
            else:
                ax.set_title(f"{name}  |  frame {fr}  |  tracks={len(items)}", fontsize=11)
            ax.axis("off")
    fig.suptitle(f"跟踪对比：{seq_name}（颜色按轨迹 ID 区分；GT 行颜色按类别）", fontsize=15)
    out = FIG / "fig06_smd_tracking_comparison.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def plot_tracking_metrics() -> None:
    d = json.loads((RES / "tracking_eval.json").read_text())
    names = list(d["trackers"].keys())
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), layout="constrained")
    ax = axes[0]
    metrics = ["MOTA", "MOTP_IoU", "IDF1", "Precision", "Recall"]
    x = np.arange(len(metrics)); w = 0.36
    for i, name in enumerate(names):
        vals = [d["trackers"][name]["aggregate"][m] for m in metrics]
        bars = ax.bar(x + (i - 0.5) * w, vals, w, label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x, metrics)
    ax.set_ylim(0, 1.12)
    ax.set_title("(a) 全部测试视频汇总指标（IoU=0.5）")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    seqs = list(next(iter(d["trackers"].values()))["per_sequence"].keys())
    x = np.arange(len(seqs)); w = 0.18
    for i, name in enumerate(names):
        mota = [d["trackers"][name]["per_sequence"][s]["MOTA"] for s in seqs]
        idf1 = [d["trackers"][name]["per_sequence"][s]["IDF1"] for s in seqs]
        ax.bar(x + (i * 2 - 1.5) * w, mota, w, label=f"{name} MOTA")
        ax.bar(x + (i * 2 - 0.5) * w, idf1, w, alpha=0.55, label=f"{name} IDF1")
    ax.set_xticks(x, [s.replace("_VIS_OB", "\nVIS_OB").replace("_VIS_Haze", "\nVIS_Haze") for s in seqs], fontsize=8)
    ax.set_ylim(-0.3, 1.05)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_title("(b) 各测试序列 MOTA / IDF1")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("SMD 多目标跟踪评估：ByteTrack vs BoT-SORT", fontsize=15)
    out = FIG / "fig07_smd_mot_metrics.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def make_tracking_demo(seq_name: str = "MVI_1609_VIS", tracker: str = "bytetrack") -> None:
    preds = json.loads((RES / f"tracking_{tracker}_preds.json").read_text()).get(seq_name, {})
    seq_dir = PROJECT_ROOT / "data/processed/tracking/test" / seq_name
    img_files = sorted((seq_dir / "img1").glob("*.jpg"))
    out_dir = RES / "demo_tracking"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"{seq_name}_{tracker}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, 15.0, (960, 540))
    if not writer.isOpened():
        print("warning: VideoWriter 无法打开，跳过演示视频")
        return

    def color_for_id(tid: int):
        hexv = COLORS_HEX[(tid * 3 + 2) % len(COLORS_HEX)].lstrip("#")
        r, g, b = (int(hexv[i:i + 2], 16) for i in (0, 2, 4))
        return (b, g, r)

    for i, ip in enumerate(img_files, start=1):
        img = cv2.imread(str(ip))
        items = preds.get(str(i), [])
        for it in items:
            x, y, w, h = it["box"]
            color = color_for_id(it["id"])
            cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), color, 2)
            lab = f"ID{it['id']} {YOLO_NAMES[it['cls']]} {it['conf']:.2f}"
            (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            y0 = max(0, int(y) - th - 5)
            cv2.rectangle(img, (int(x), y0), (int(x) + tw + 4, int(y)), color, -1)
            cv2.putText(img, lab, (int(x) + 2, int(y) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, f"SMD {seq_name} | {tracker} | frame {i}/{len(img_files)} | tracks={len(items)}",
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, f"SMD {seq_name} | {tracker} | frame {i}/{len(img_files)} | tracks={len(items)}",
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        writer.write(img)
    writer.release()
    print("saved", out_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(PROJECT_ROOT / "results/runs/yolo11s_smd_640"))
    ap.add_argument("--weights", default=str(PROJECT_ROOT / "results/runs/yolo11s_smd_640/weights/best.pt"))
    ap.add_argument("--eval-json", default=str(PROJECT_ROOT / "results/eval_yolo11s_smd_640/eval_summary.json"))
    ap.add_argument("--conf", type=float, default=None, help="画预测图的 conf；默认用阈值分析最优 F1 阈值")
    ap.add_argument("--skip-tracking", action="store_true")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    weights = Path(args.weights)
    eval_json = Path(args.eval_json)

    if (run_dir / "results.csv").exists():
        plot_training(run_dir)
    if eval_json.exists():
        plot_detection_metrics(eval_json)
        preds_path = eval_json.parent / "preds_test.json"
        if preds_path.exists():
            gt, _ = load_gt("test")
            th = threshold_analysis(json.loads(preds_path.read_text()), gt)
            (RES / "threshold_analysis.json").write_text(json.dumps(th, ensure_ascii=False, indent=2))
            plot_threshold(th)
            print("best F1:", th["best_f1"])
            if args.conf is None:
                args.conf = th["best_f1"]["conf"]
    if args.conf is None:
        args.conf = 0.25
    if weights.exists():
        plot_predictions(str(weights), conf=args.conf)

    if not args.skip_tracking and (RES / "tracking_eval.json").exists():
        plot_tracking_metrics()
        if (RES / "tracking_bytetrack_preds.json").exists() and (RES / "tracking_botsort_preds.json").exists():
            plot_tracking_comparison("MVI_1609_VIS")
            make_tracking_demo("MVI_1609_VIS", "bytetrack")


if __name__ == "__main__":
    main()