#!/usr/bin/env python3
"""SMD 测试视频多目标跟踪：ByteTrack / BoT-SORT + CLEAR MOT / IDF1 评估。

跟踪 GT 来自官方 TrackGT（以轨迹元素下标作为 ID），仅保留 5 类水面目标，
帧率降采样到 15 fps，画面缩放到 960×540。评估采用 IoU=0.5 的逐帧匈牙利匹配
（类别无关），指标：MOTA、MOTP(IoU)、IDF1、IDSW、Precision、Recall。

用法：
    python src/track_and_eval.py --weights results/runs/yolo11s_smd_640/weights/best.pt
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
import ultralytics.trackers.utils.matching as _ul_matching

# 本环境未安装可选依赖 lap；Ultralytics 的 linear_assignment(use_lap=False) 使用
# scipy.optimize.linear_sum_assignment 做同一匈牙利匹配，跟踪器内部调用走该分支。
_ul_linear_assignment = _ul_matching.linear_assignment


def _linear_assignment_no_lap(cost_matrix, thresh, use_lap=True):
    return _ul_linear_assignment(cost_matrix, thresh, use_lap=False)


_ul_matching.linear_assignment = _linear_assignment_no_lap

from smd_utils import PROJECT_ROOT, YOLO_NAMES

TRK_ROOT = PROJECT_ROOT / "data" / "processed" / "tracking" / "test"
RES = PROJECT_ROOT / "results"
MATCH_IOU = 0.5


def load_gt(seq_dir: Path):
    gt = {}
    for line in (seq_dir / "gt" / "gt.txt").read_text().splitlines():
        if not line.strip():
            continue
        p = line.split(",")
        fr, gid = int(p[0]), int(p[1])
        x, y, w, h = map(float, p[2:6])
        cls = int(p[7])
        gt.setdefault(fr, []).append({"id": gid, "box": [x, y, w, h], "cls": cls})
    return gt


def iou_xywh(a, b):
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def iou_matrix(gt_boxes, pred_boxes):
    m = np.zeros((len(gt_boxes), len(pred_boxes)), dtype=np.float64)
    for i, g in enumerate(gt_boxes):
        for j, p in enumerate(pred_boxes):
            m[i, j] = iou_xywh(g, p)
    return m


def frame_match(gt_list, pred_list, thr=MATCH_IOU):
    """返回 (matches[(gt_id,pred_id)], n_gt, n_pred, iou_sum)；按 IoU 最大化加权匹配。"""
    if not gt_list or not pred_list:
        return [], len(gt_list), len(pred_list), 0.0
    iou = iou_matrix([g["box"] for g in gt_list], [p["box"] for p in pred_list])
    wmat = np.where(iou >= thr, iou, 0.0)
    rows, cols = linear_sum_assignment(-wmat)
    matches = []
    iou_sum = 0.0
    for r, c in zip(rows, cols):
        if iou[r, c] >= thr:
            matches.append((gt_list[r]["id"], pred_list[c]["id"]))
            iou_sum += float(iou[r, c])
    return matches, len(gt_list), len(pred_list), iou_sum


def evaluate(gt_by_frame: dict, pred_by_frame: dict) -> dict:
    total_gt = total_pred = tp = fp = fn = idsw = 0
    iou_sum = 0.0
    pair_counts: dict[tuple[int, int], int] = {}
    last_pred_for_gt: dict[int, int] = {}
    gt_ids, pred_ids = set(), set()

    frames = sorted(set(gt_by_frame) | set(pred_by_frame))
    for fr in frames:
        g = gt_by_frame.get(fr, [])
        p = pred_by_frame.get(fr, [])
        matches, ng, npred, isum = frame_match(g, p)
        total_gt += ng
        total_pred += npred
        tp += len(matches)
        fp += npred - len(matches)
        fn += ng - len(matches)
        iou_sum += isum
        for gid, pid in matches:
            gt_ids.add(gid)
            pred_ids.add(pid)
            pair_counts[(gid, pid)] = pair_counts.get((gid, pid), 0) + 1
            if gid in last_pred_for_gt and last_pred_for_gt[gid] != pid:
                idsw += 1
            last_pred_for_gt[gid] = pid

    # IDF1：全局 ID 匹配（最大化匹配帧数）
    gid_list = sorted(gt_ids)
    pid_list = sorted(pred_ids)
    idtp = 0
    if gid_list and pid_list:
        cnt = np.zeros((len(gid_list), len(pid_list)), dtype=np.int64)
        gidx = {g: i for i, g in enumerate(gid_list)}
        pidx = {p: j for j, p in enumerate(pid_list)}
        for (g, p), c in pair_counts.items():
            cnt[gidx[g], pidx[p]] = c
        ri, ci = linear_sum_assignment(-cnt)
        idtp = int(cnt[ri, ci].sum())
    idfn = total_gt - idtp
    idfp = total_pred - idtp
    mota = 1.0 - (fn + fp + idsw) / total_gt if total_gt else 0.0
    motp = iou_sum / tp if tp else 0.0
    idf1 = (2 * idtp) / (2 * idtp + idfp + idfn) if (2 * idtp + idfp + idfn) else 0.0
    prec = tp / total_pred if total_pred else 0.0
    rec = tp / total_gt if total_gt else 0.0
    return {
        "total_gt": total_gt, "total_pred": total_pred, "tp": tp, "fp": fp, "fn": fn,
        "idsw": idsw, "idtp": idtp, "idfp": idfp, "idfn": idfn,
        "MOTA": round(float(mota), 4), "MOTP_IoU": round(float(motp), 4),
        "IDF1": round(float(idf1), 4), "IDSW": int(idsw),
        "Precision": round(float(prec), 4), "Recall": round(float(rec), 4),
    }


def run_tracker(weights: str, seq_dir: Path, tracker_cfg: str, args) -> dict[int, list[dict]]:
    """逐帧调用 Ultralytics model.track，返回 {frame_idx(1-based): [ {id, box, conf, cls} ]}。"""
    model = YOLO(weights)
    img_files = sorted((seq_dir / "img1").glob("*.jpg"))
    preds: dict[int, list[dict]] = {}
    t0 = time.time()
    for i, ip in enumerate(img_files, start=1):
        frame = cv2.imread(str(ip))
        r = model.track(
            source=frame, persist=True, tracker=tracker_cfg,
            conf=args.conf, iou=args.iou, imgsz=args.imgsz, device=args.device,
            verbose=False, classes=None,
        )[0]
        items = []
        if r.boxes is not None and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            clss = r.boxes.cls.cpu().numpy().astype(int)
            ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else -np.ones(len(xyxy), dtype=int)
            for (x1, y1, x2, y2), c, cl, tid in zip(xyxy, confs, clss, ids):
                items.append(
                    {
                        "id": int(tid), "box": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                        "conf": float(c), "cls": int(cl),
                    }
                )
        preds[i] = items
        if i % 50 == 0 or i == len(img_files):
            print(f"    {seq_dir.name} [{tracker_cfg}] {i}/{len(img_files)} frames ({time.time() - t0:.1f}s)")
    return preds


def aggregate_metrics(per_seq: dict) -> dict:
    keys = ["total_gt", "total_pred", "tp", "fp", "fn", "idsw", "idtp", "idfp", "idfn"]
    agg = {k: int(sum(v[k] for v in per_seq.values())) for k in keys}
    agg["MOTA"] = round(1.0 - (agg["fn"] + agg["fp"] + agg["idsw"]) / agg["total_gt"], 4) if agg["total_gt"] else 0.0
    # 加权平均 IoU：用 tp 加权
    agg["MOTP_IoU"] = round(
        float(sum(v["MOTP_IoU"] * v["tp"] for v in per_seq.values()) / agg["tp"]), 4
    ) if agg["tp"] else 0.0
    denom = 2 * agg["idtp"] + agg["idfp"] + agg["idfn"]
    agg["IDF1"] = round(2 * agg["idtp"] / denom, 4) if denom else 0.0
    agg["Precision"] = round(agg["tp"] / agg["total_pred"], 4) if agg["total_pred"] else 0.0
    agg["Recall"] = round(agg["tp"] / agg["total_gt"], 4) if agg["total_gt"] else 0.0
    agg["IDSW"] = agg["idsw"]
    return agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(PROJECT_ROOT / "results/runs/yolo11s_smd_640/weights/best.pt"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--trackers", default="bytetrack.yaml,botsort.yaml")
    ap.add_argument("--seqs", default="", help="逗号分隔的视频名；留空则跑 tracking/test 下全部序列")
    args = ap.parse_args()

    seq_dirs = sorted([d for d in TRK_ROOT.iterdir() if d.is_dir()])
    if args.seqs:
        wanted = set(args.seqs.split(","))
        seq_dirs = [d for d in seq_dirs if d.name in wanted]
    if not seq_dirs:
        raise SystemExit("未找到跟踪测试序列，请先运行 src/prepare_dataset.py")

    summary = {"weights": args.weights, "conf": args.conf, "iou": args.iou, "trackers": {}}
    for tracker_cfg in [t.strip() for t in args.trackers.split(",") if t.strip()]:
        name = tracker_cfg.replace(".yaml", "")
        per_seq = {}
        preds_all = {}
        print(f"\n=== tracker: {tracker_cfg} ===")
        for seq_dir in seq_dirs:
            gt = load_gt(seq_dir)
            preds = run_tracker(args.weights, seq_dir, tracker_cfg, args)
            preds_all[seq_dir.name] = preds
            m = evaluate(gt, preds)
            m["n_frames"] = len(list((seq_dir / "img1").glob("*.jpg")))
            per_seq[seq_dir.name] = m
            print(f"  {seq_dir.name}: " + json.dumps(m, ensure_ascii=False))
        agg = aggregate_metrics(per_seq)
        summary["trackers"][name] = {"per_sequence": per_seq, "aggregate": agg}
        print(f"  AGG[{name}]: " + json.dumps(agg, ensure_ascii=False))
        with open(RES / f"tracking_{name}_preds.json", "w", encoding="utf-8") as f:
            json.dump(preds_all, f)

    with open(RES / "tracking_eval.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    lines = [
        "| 跟踪器 | 序列 | MOTA↑ | MOTP(IoU)↑ | IDF1↑ | IDSW↓ | Precision↑ | Recall↑ | GT 框 | 预测框 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, data in summary["trackers"].items():
        a = data["aggregate"]
        lines.append(
            f"| {name} | **全部** | {a['MOTA']:.3f} | {a['MOTP_IoU']:.3f} | {a['IDF1']:.3f} | {a['IDSW']} | "
            f"{a['Precision']:.3f} | {a['Recall']:.3f} | {a['total_gt']} | {a['total_pred']} |"
        )
        for seq, m in data["per_sequence"].items():
            lines.append(
                f"| {name} | {seq} | {m['MOTA']:.3f} | {m['MOTP_IoU']:.3f} | {m['IDF1']:.3f} | {m['IDSW']} | "
                f"{m['Precision']:.3f} | {m['Recall']:.3f} | {m['total_gt']} | {m['total_pred']} |"
            )
    (RES / "tracking_eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()