#!/usr/bin/env python3
"""SMD（Singapore Maritime Dataset）标注解析与路径工具。

原始数据布局（解压并整理后）::

    data/raw/smd/
      VIS_Onshore/{Videos,ObjectGT,TrackGT,HorizonGT}
      VIS_Onboard/{Videos,ObjectGT,TrackGT,HorizonGT}
      NIR/{Videos,ObjectGT,TrackGT,HorizonGT}

每个 ObjectGT 文件的 `structXML` 第 f 个元素对应第 f 帧的检测框；
每个 TrackGT 文件的 `Track` 第 k 个元素对应第 k 条轨迹（以元素下标作为轨迹 ID）。
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import scipy.io as sio

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SMD_RAW = PROJECT_ROOT / "data" / "raw" / "smd"
SUBSETS = ["VIS_Onshore", "VIS_Onboard", "NIR"]
SUBSET_NAMES_ZH = {"VIS_Onshore": "可见光岸基", "VIS_Onboard": "可见光船载", "NIR": "近红外"}

# SMD 原始类别（objects_dict）
SMD_CLASSES = {
    1: "Ferry",
    2: "Buoy",
    3: "Vessel/ship",
    4: "Speed boat",
    5: "Boat",
    6: "Kayak",
    7: "Sail boat",
    8: "Swimming person",
    9: "Flying bird/plane",
    10: "Other",
}

# 本项目 5 类水面目标（剔除样本极少的 8/9/10 类；5/6/7 类合并为 small_boat 以缓解长尾）
YOLO_NAMES = ["ferry", "buoy", "vessel", "speed_boat", "small_boat"]
RAW_TO_YOLO = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 4, 7: 4}
YOLO_NAMES_ZH = {
    "ferry": "渡轮",
    "buoy": "浮标",
    "vessel": "轮船",
    "speed_boat": "快艇",
    "small_boat": "小型船艇",
}

# 可视化配色（CVG/BGR 与 matplotlib 十六进制各一套）
COLORS_HEX = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#46f0f0", "#f032e6"]


def unwrap(x):
    """解包 scipy.io.loadmat 产生的 1×1 object ndarray。"""
    x = np.asarray(x)
    while x.dtype == object and x.size == 1:
        x = np.asarray(x.flat[0])
    return x


def parse_object_gt(mat_path: Path) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """读取 ObjectGT: 返回 {frame_idx: (boxes[N,4] xywh 原图 1920×1080, cls[N] 原始类别)}。"""
    s = sio.loadmat(mat_path)["structXML"][0]
    out: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for f, el in enumerate(s):
        bb = unwrap(el["BB"]).astype(np.float64)
        ob = unwrap(el["Object"]).astype(np.int64).ravel()
        if bb.size == 0:
            continue
        bb = bb.reshape(-1, 4)
        if len(ob) == 1 and len(bb) > 1:
            ob = np.repeat(ob, len(bb))
        if len(ob) != len(bb):
            raise ValueError(f"{mat_path.name} frame {f}: {len(bb)} boxes vs {len(ob)} classes")
        ok = (bb[:, 0] >= 0) & (bb[:, 2] > 1) & (bb[:, 3] > 1)
        if ok.any():
            out[int(f)] = (bb[ok], ob[ok])
    return out


def parse_track_gt(mat_path: Path) -> List[dict]:
    """读取 TrackGT: 返回轨迹列表，每条轨迹含 track_id、逐帧 boxes/classes（保留原始类别）。"""
    t = sio.loadmat(mat_path)["Track"]
    tracks: List[dict] = []
    for k in range(t.shape[1]):
        el = t[0, k]
        bb = unwrap(el["BB"]).astype(np.float64).reshape(-1, 4)
        ob = unwrap(el["Object"]).astype(np.int64).ravel()
        if len(ob) != len(bb):
            raise ValueError(f"{mat_path.name} track {k}: {len(bb)} rows vs {len(ob)} classes")
        valid = (bb[:, 0] >= 0) & (bb[:, 2] > 1) & (bb[:, 3] > 1)
        if not valid.any():
            continue
        frames = np.where(valid)[0].astype(int)
        tracks.append(
            {
                "track_id": int(k),
                "frames": frames,
                "boxes": bb[frames],          # xywh 原图坐标
                "classes": ob[frames],        # 原始 SMD 类别
            }
        )
    return tracks


def video_path(subset: str, stem: str) -> Path:
    return SMD_RAW / subset / "Videos" / f"{stem}.avi"


def object_gt_path(subset: str, stem: str) -> Path:
    return SMD_RAW / subset / "ObjectGT" / f"{stem}_ObjectGT.mat"


def track_gt_path(subset: str, stem: str) -> Path:
    return SMD_RAW / subset / "TrackGT" / f"{stem}_TrackGT.mat"


def list_annotated_stems() -> List[Tuple[str, str]]:
    """返回存在 ObjectGT、TrackGT 与视频的 (subset, stem)，按 subset、stem 排序。"""
    pairs: List[Tuple[str, str]] = []
    for subset in SUBSETS:
        gt_dir = SMD_RAW / subset / "ObjectGT"
        trk_dir = SMD_RAW / subset / "TrackGT"
        for p in sorted(gt_dir.glob("*_ObjectGT.mat")):
            stem = p.name[: -len("_ObjectGT.mat")]
            if (trk_dir / f"{stem}_TrackGT.mat").exists() and video_path(subset, stem).exists():
                pairs.append((subset, stem))
    return pairs


def video_meta(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {path}")
    meta = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        "n_frames_meta": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    return meta


def read_frames(path: Path, wanted: List[int]) -> Dict[int, np.ndarray]:
    """顺序读取指定原始帧号，返回 {frame_idx: BGR frame}。"""
    wanted = sorted(set(int(i) for i in wanted))
    if not wanted:
        return {}
    wset = set(wanted)
    max_idx = max(wanted)
    out: Dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(str(path))
    idx = 0
    while idx <= max_idx:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in wset:
            out[idx] = frame
        idx += 1
    cap.release()
    return out


def condition_of(stem: str, subset: str) -> str:
    """从视频名推断采集条件（SMD 在文件名中标注 Haze/Rain 等）。"""
    low = stem.lower()
    if "haze" in low:
        return "haze"
    if "rain" in low:
        return "rain"
    if "dark" in low:
        return "dark"
    if subset == "NIR":
        return "nir_clear"
    return "clear"


def class_color_bgr(yolo_cls: int) -> Tuple[int, int, int]:
    """HEX → OpenCV BGR。"""
    hexv = COLORS_HEX[yolo_cls % len(COLORS_HEX)].lstrip("#")
    r, g, b = (int(hexv[i : i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)


def draw_box(frame: np.ndarray, xywh, cls_id: int, label: str, thickness: int = 2, font_scale: float = 0.55):
    x, y, w, h = [int(round(v)) for v in xywh]
    color = class_color_bgr(cls_id)
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    y0 = max(0, y - th - 5)
    cv2.rectangle(frame, (x, y0), (x + tw + 4, y), color, -1)
    cv2.putText(frame, label, (x + 2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)