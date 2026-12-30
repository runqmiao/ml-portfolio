#!/usr/bin/env python3
"""构建 SMD 检测数据集与跟踪测试集。

- 按视频固定分层划分 train/val/test（无同视频帧泄漏）
- 检测：抽帧到 960×540，生成 YOLO 5 类标签（ferry/buoy/vessel/speed_boat/small_boat）
- 跟踪：为 test 中 4 个演示视频抽 15 fps 连续帧，生成 MOTChallenge 风格 GT

用法：
    python src/prepare_dataset.py
"""
from __future__ import annotations

import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from smd_utils import (
    PROJECT_ROOT,
    RAW_TO_YOLO,
    SMD_RAW,
    SUBSETS,
    YOLO_NAMES,
    list_annotated_stems,
    parse_object_gt,
    parse_track_gt,
    video_path,
)

DET_ROOT = PROJECT_ROOT / "data" / "processed" / "detection"
TRK_ROOT = PROJECT_ROOT / "data" / "processed" / "tracking" / "test"
RES = PROJECT_ROOT / "results"
RES.mkdir(exist_ok=True)

OUT_W, OUT_H = 960, 540
DET_STRIDE = {"train": 15, "val": 10, "test": 10}  # 30 fps 原始帧下的抽帧步长
TRACK_STRIDE = 2                                   # 15 fps

# 固定划分（按视频，seed-free 可复现；兼顾条件、子集与轨迹丰富度）
TEST_VIDEOS = {
    "VIS_Onshore": ["MVI_1609_VIS", "MVI_1587_VIS", "MVI_1474_VIS", "MVI_1584_VIS", "MVI_1448_VIS_Haze"],
    "VIS_Onboard": ["MVI_0799_VIS_OB"],
    "NIR": ["MVI_1463_NIR", "MVI_1541_NIR", "MVI_1527_NIR", "MVI_0895_NIR_Haze"],
}
VAL_VIDEOS = {
    "VIS_Onshore": ["MVI_1617_VIS", "MVI_1614_VIS", "MVI_1613_VIS", "MVI_1486_VIS", "MVI_1583_VIS"],
    "VIS_Onboard": ["MVI_0790_VIS_OB"],
    "NIR": ["MVI_1524_NIR", "MVI_1545_NIR", "MVI_1523_NIR"],
}
# 用于跟踪演示的 4 个 test 视频（每子集至少 1 个，含一条雾天视频）
TRACK_DEMO_VIDEOS = {
    "VIS_Onshore": ["MVI_1609_VIS", "MVI_1448_VIS_Haze"],
    "VIS_Onboard": ["MVI_0799_VIS_OB"],
    "NIR": ["MVI_1463_NIR"],
}


def clean_dirs() -> None:
    for split in ["train", "val", "test"]:
        for sub in ["images", "labels"]:
            d = DET_ROOT / sub / split
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)
    if TRK_ROOT.exists():
        shutil.rmtree(TRK_ROOT)
    TRK_ROOT.mkdir(parents=True, exist_ok=True)


def make_splits():
    annotated = list_annotated_stems()
    split_of = {}
    for subset, stems in [(s, [st for (sub, st) in annotated if sub == s]) for s in SUBSETS]:
        test = set(TEST_VIDEOS[subset])
        val = set(VAL_VIDEOS[subset])
        assert test <= set(stems), f"{subset}: test 不在有标注列表 {test - set(stems)}"
        assert val <= set(stems), f"{subset}: val 不在有标注列表 {val - set(stems)}"
        assert not (test & val), f"{subset}: test/val 重叠 {test & val}"
        for st in stems:
            split_of[(subset, st)] = "test" if st in test else ("val" if st in val else "train")
    return annotated, split_of


def yolo_lines(boxes: np.ndarray, cls: np.ndarray, vw: int, vh: int, scale_x: float, scale_y: float) -> list[str]:
    lines = []
    for (x, y, w, h), c in zip(boxes, cls):
        c = int(c)
        if c not in RAW_TO_YOLO:
            continue
        x0, y0 = max(0.0, x * scale_x), max(0.0, y * scale_y)
        x1, y1 = min(OUT_W, (x + w) * scale_x), min(OUT_H, (y + h) * scale_y)
        bw, bh = x1 - x0, y1 - y0
        if bw < 2 or bh < 2:
            continue
        lines.append(
            f"{RAW_TO_YOLO[c]} {(x0 + bw / 2) / OUT_W:.6f} {(y0 + bh / 2) / OUT_H:.6f} "
            f"{bw / OUT_W:.6f} {bh / OUT_H:.6f}"
        )
    return lines


def extract_detection(annotated, split_of):
    stats = {
        split: {
            "videos": [],
            "images": 0,
            "boxes": 0,
            "empty_label_images": 0,
            "class_boxes": Counter(),
        }
        for split in ["train", "val", "test"]
    }

    for subset, stem in annotated:
        split = split_of[(subset, stem)]
        stride = DET_STRIDE[split]
        vp = video_path(subset, stem)
        obj = parse_object_gt(SMD_RAW / subset / "ObjectGT" / f"{stem}_ObjectGT.mat")
        cap = cv2.VideoCapture(str(vp))
        vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        sx, sy = OUT_W / vw, OUT_H / vh
        img_dir = DET_ROOT / "images" / split
        lbl_dir = DET_ROOT / "labels" / split

        n_saved = 0
        f = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if f % stride == 0:
                name = f"{stem}__f{f:04d}"
                img_path = img_dir / f"{name}.jpg"
                lbl_path = lbl_dir / f"{name}.txt"
                small = cv2.resize(frame, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(img_path), small, [cv2.IMWRITE_JPEG_QUALITY, 88])
                boxes, cls = obj.get(f, (np.zeros((0, 4)), np.zeros((0,), int)))
                lines = yolo_lines(boxes, cls, vw, vh, sx, sy)
                lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                st = stats[split]
                st["images"] += 1
                st["boxes"] += len(lines)
                if not lines:
                    st["empty_label_images"] += 1
                for ln in lines:
                    st["class_boxes"][YOLO_NAMES[int(ln.split()[0])]] += 1
                n_saved += 1
            f += 1
        cap.release()
        stats[split]["videos"].append(stem)
        print(f"[det-{split:5s}] {subset:12s} {stem:22s} saved {n_saved} frames (stride={stride})")

    data_yaml = DET_ROOT / "data.yaml"
    data_yaml.write_text(
        f"path: {DET_ROOT.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n"
        f"nc: {len(YOLO_NAMES)}\n"
        f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(YOLO_NAMES)),
        encoding="utf-8",
    )
    return stats, data_yaml


def extract_tracking():
    stats = {}
    for subset, stems in TRACK_DEMO_VIDEOS.items():
        for stem in stems:
            vp = video_path(subset, stem)
            obj = parse_object_gt(SMD_RAW / subset / "ObjectGT" / f"{stem}_ObjectGT.mat")
            tracks = parse_track_gt(SMD_RAW / subset / "TrackGT" / f"{stem}_TrackGT.mat")
            cap = cv2.VideoCapture(str(vp))
            vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            sx, sy = OUT_W / vw, OUT_H / vh

            seq_dir = TRK_ROOT / stem
            (seq_dir / "img1").mkdir(parents=True, exist_ok=True)
            (seq_dir / "gt").mkdir(parents=True, exist_ok=True)

            kept_orig_frames = []
            f = 0
            out_idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if f % TRACK_STRIDE == 0:
                    out_idx += 1
                    small = cv2.resize(frame, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
                    cv2.imwrite(str(seq_dir / "img1" / f"{out_idx:06d}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    kept_orig_frames.append(f)
                f += 1
            cap.release()
            orig_to_out = {of: i + 1 for i, of in enumerate(kept_orig_frames)}
            seq_len = len(kept_orig_frames)

            gt_lines = []
            n_boxes = 0
            cls_counter = Counter()
            kept_track_ids = set()
            for tr in tracks:
                tid = tr["track_id"] + 1  # 1-based MOT id
                for fr, bb, rc in zip(tr["frames"], tr["boxes"], tr["classes"]):
                    fr = int(fr)
                    if fr not in orig_to_out:
                        continue
                    rc = int(rc)
                    if rc not in RAW_TO_YOLO:
                        continue
                    x, y, w, h = bb
                    x0, y0 = max(0.0, x * sx), max(0.0, y * sy)
                    x1, y1 = min(OUT_W, (x + w) * sx), min(OUT_H, (y + h) * sy)
                    bw, bh = x1 - x0, y1 - y0
                    if bw < 2 or bh < 2:
                        continue
                    yc = RAW_TO_YOLO[rc]
                    gt_lines.append(
                        f"{orig_to_out[fr]},{tid},{x0:.2f},{y0:.2f},{bw:.2f},{bh:.2f},1,{yc},1"
                    )
                    n_boxes += 1
                    cls_counter[YOLO_NAMES[yc]] += 1
                    kept_track_ids.add(tid)
            # 按 frame, id 排序，便于人工检查与评测
            gt_lines.sort(key=lambda s: (int(s.split(",")[0]), int(s.split(",")[1])))
            (seq_dir / "gt" / "gt.txt").write_text("\n".join(gt_lines) + "\n", encoding="utf-8")
            (seq_dir / "seqinfo.ini").write_text(
                f"[Sequence]\nname={stem}\nimDir=img1\nframeRate={fps / TRACK_STRIDE:.1f}\n"
                f"seqLength={seq_len}\nimWidth={OUT_W}\nimHeight={OUT_H}\nimExt=.jpg\n",
                encoding="utf-8",
            )
            stats[stem] = {
                "subset": subset,
                "source_fps": fps,
                "track_fps": fps / TRACK_STRIDE,
                "stride": TRACK_STRIDE,
                "seq_length": seq_len,
                "gt_boxes": n_boxes,
                "n_gt_tracks": len(kept_track_ids),
                "class_boxes": dict(cls_counter),
            }
            print(
                f"[track] {subset:12s} {stem:22s} seq_len={seq_len} gt_tracks={len(kept_track_ids)} boxes={n_boxes}"
            )
    return stats


def main():
    clean_dirs()
    annotated, split_of = make_splits()
    split_info = {s: sorted(st for (sub, st), sp in split_of.items() if sp == s) for s in ["train", "val", "test"]}
    with open(RES / "split.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, ensure_ascii=False, indent=2)

    det_stats, data_yaml = extract_detection(annotated, split_of)
    trk_stats = extract_tracking()

    summary = {
        "detection": {
            split: {
                "videos": st["videos"],
                "n_videos": len(st["videos"]),
                "images": st["images"],
                "boxes": st["boxes"],
                "empty_label_images": st["empty_label_images"],
                "class_boxes": dict(st["class_boxes"]),
            }
            for split, st in det_stats.items()
        },
        "tracking_test": trk_stats,
        "sampling": {
            "output_size": [OUT_W, OUT_H],
            "detection_stride": DET_STRIDE,
            "tracking_stride": TRACK_STRIDE,
        },
        "data_yaml": str(data_yaml),
    }
    with open(RES / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== dataset summary ===")
    for split, st in summary["detection"].items():
        print(f"{split}: {st['n_videos']} videos, {st['images']} images, {st['boxes']} boxes, empty={st['empty_label_images']}")
        print("   ", st["class_boxes"])
    print("tracking:", json.dumps(trk_stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()