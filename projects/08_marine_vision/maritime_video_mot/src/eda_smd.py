#!/usr/bin/env python3
"""SMD 数据体检：视频/帧/框/类别/轨迹统计 + 样例图 + 总览图。

用法：
    python src/eda_smd.py
输出：
    results/eda_smd.json, results/smd_videos.csv
    figures/fig01_smd_samples.png, figures/fig02_smd_overview.png
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from smd_utils import (
    PROJECT_ROOT,
    SMD_CLASSES,
    SMD_RAW,
    SUBSET_NAMES_ZH,
    SUBSETS,
    YOLO_NAMES,
    YOLO_NAMES_ZH,
    RAW_TO_YOLO,
    condition_of,
    list_annotated_stems,
    parse_object_gt,
    parse_track_gt,
    read_frames,
    video_meta,
    video_path,
)

FIG = PROJECT_ROOT / "figures"
RES = PROJECT_ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Arial Unicode MS", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"


def collect() -> tuple[dict, pd.DataFrame]:
    annotated = list_annotated_stems()
    ann_keys = {(s, stem) for s, stem in annotated}

    subset_total = Counter()
    subset_annotated = Counter()
    for subset in SUBSETS:
        for p in (SMD_RAW / subset / "Videos").glob("*.avi"):
            subset_total[subset] += 1
            if (subset, p.stem) in ann_keys:
                subset_annotated[subset] += 1

    rows = []
    raw_class_counts = Counter()
    yolo_class_counts = Counter()
    yolo_class_by_subset = defaultdict(Counter)
    track_len_all = []
    objs_per_frame = Counter()
    nonempty_counts = []

    for subset, stem in annotated:
        obj = parse_object_gt(SMD_RAW / subset / "ObjectGT" / f"{stem}_ObjectGT.mat")
        tracks = parse_track_gt(SMD_RAW / subset / "TrackGT" / f"{stem}_TrackGT.mat")
        meta = video_meta(video_path(subset, stem))

        n_boxes = 0
        per_frame = Counter()
        class_here = Counter()
        for f, (boxes, cls) in obj.items():
            for c in cls:
                raw_class_counts[int(c)] += 1
                class_here[int(c)] += 1
                if int(c) in RAW_TO_YOLO:
                    yc = RAW_TO_YOLO[int(c)]
                    yolo_class_counts[YOLO_NAMES[yc]] += 1
                    yolo_class_by_subset[subset][YOLO_NAMES[yc]] += 1
            n_boxes += len(boxes)
            per_frame[int(f)] = len(boxes)
        nonempty_counts.append(len(obj))
        track_len_all.extend(len(t["frames"]) for t in tracks)

        row = {
            "subset": subset,
            "video": stem,
            "condition": condition_of(stem, subset),
            "width": meta["width"],
            "height": meta["height"],
            "fps": meta["fps"],
            "n_frames_video": meta["n_frames_meta"],
            "n_frames_object_gt": max(obj.keys()) + 1 if obj else 0,
            "n_frames_with_obj": len(obj),
            "n_boxes": n_boxes,
            "n_tracks": len(tracks),
            "n_track_rows": int(sum(len(t["frames"]) for t in tracks)),
            "mean_boxes_per_nonempty_frame": round(n_boxes / max(len(obj), 1), 2),
        }
        for raw_id, name in SMD_CLASSES.items():
            row[f"raw_{name.replace('/', '_').replace(' ', '_')}"] = class_here.get(raw_id, 0)
        rows.append(row)

        # 单帧物体数分布（包含空帧：ObjectGT 标注帧总数 - 非空帧数）
        n_gt_frames = max(obj.keys()) + 1 if obj else 0
        objs_per_frame[0] += max(0, n_gt_frames - len(obj))
        for n in per_frame.values():
            objs_per_frame[n] += 1

    df = pd.DataFrame(rows).sort_values(["subset", "video"]).reset_index(drop=True)

    summary = {
        "subsets": {
            s: {
                "videos_total": subset_total[s],
                "videos_annotated": subset_annotated[s],
                "videos_unannotated": subset_total[s] - subset_annotated[s],
            }
            for s in SUBSETS
        },
        "total_videos": sum(subset_total.values()),
        "total_annotated_videos": int(len(df)),
        "total_annotated_frames": int(df["n_frames_with_obj"].sum()) if len(df) else 0,
        "total_boxes": int(df["n_boxes"].sum()) if len(df) else 0,
        "total_tracks": int(df["n_tracks"].sum()) if len(df) else 0,
        "raw_class_counts": {SMD_CLASSES[k]: int(raw_class_counts.get(k, 0)) for k in range(1, 11)},
        "yolo_class_counts": {k: int(yolo_class_counts.get(k, 0)) for k in YOLO_NAMES},
        "yolo_class_by_subset": {
            s: {k: int(yolo_class_by_subset[s].get(k, 0)) for k in YOLO_NAMES} for s in SUBSETS
        },
        "conditions": dict(
            sorted(Counter(condition_of(stem, sub) for sub, stem in annotated).items())
        ),
        "resolutions": dict(
            sorted(Counter(f"{r.width}x{r.height}" for r in df.itertuples()).items())
        ),
        "fps_counts": dict(sorted(Counter(round(float(v), 1) for v in df["fps"]).items())),
        "track_length": {
            "n": int(len(track_len_all)),
            "mean": float(np.mean(track_len_all)) if track_len_all else 0,
            "median": float(np.median(track_len_all)) if track_len_all else 0,
            "min": int(np.min(track_len_all)) if track_len_all else 0,
            "max": int(np.max(track_len_all)) if track_len_all else 0,
        },
        "boxes_per_nonempty_frame": {
            "mean": float(df["mean_boxes_per_nonempty_frame"].mean()) if len(df) else 0,
            "max": int(df["mean_boxes_per_nonempty_frame"].max()) if len(df) else 0,
        },
    }
    summary["objects_per_gt_frame_hist"] = {str(k): int(objs_per_frame[k]) for k in sorted(objs_per_frame)}
    return summary, df


def make_sample_figure(df: pd.DataFrame) -> None:
    # 选 6 个有代表性的视频/帧：岸基清晰、岸基雾、岸基雨（若有）、船载、近红外、近红外雾
    def first_video(subset, cond_pred=lambda s, c: True):
        sub = df[df.subset == subset]
        for r in sub.itertuples():
            if cond_pred(r.video, r.condition):
                return r.video, r.condition
        return None

    picks = []
    for subset, pred, tag in [
        ("VIS_Onshore", lambda s, c: c == "clear", "岸基 · 清晰"),
        ("VIS_Onshore", lambda s, c: c == "haze", "岸基 · 雾"),
        ("VIS_Onshore", lambda s, c: c == "rain", "岸基 · 雨"),
        ("VIS_Onboard", lambda s, c: True, "船载 · 清晰"),
        ("NIR", lambda s, c: c != "haze", "近红外 · 清晰"),
        ("NIR", lambda s, c: c == "haze", "近红外 · 雾"),
    ]:
        got = first_video(subset, pred)
        if got:
            picks.append((subset, got[0], tag))

    # 若某些条件（如雨）不存在，用剩余视频补足到 6 个
    used = {(s, v) for s, v, _ in picks}
    if len(picks) < 6:
        for r in df.itertuples():
            if (r.subset, r.video) not in used:
                picks.append((r.subset, r.video, f"{SUBSET_NAMES_ZH[r.subset]} · {r.condition}"))
                used.add((r.subset, r.video))
            if len(picks) >= 6:
                break

    fig, axes = plt.subplots(3, 2, figsize=(14, 12), layout="constrained")
    for ax, (subset, stem, tag) in zip(axes.ravel(), picks):
        obj = parse_object_gt(SMD_RAW / subset / "ObjectGT" / f"{stem}_ObjectGT.mat")
        # 选一个目标框数量多、且包含目标类别的非空帧（优先前 150 帧）
        best_f, best_score = None, -1
        for f, (boxes, cls) in obj.items():
            if f > 150:
                continue
            score = len(boxes) * 2 + sum(1 for c in cls if c in RAW_TO_YOLO)
            if score > best_score and len(boxes) >= 1:
                best_score, best_f = score, f
        if best_f is None:
            best_f = sorted(obj.keys())[0]
        frame = read_frames(video_path(subset, stem), [best_f])[best_f]
        frame = frame[:, :, ::-1].copy()  # BGR → RGB
        ax.imshow(frame)
        boxes, cls = obj[best_f]
        for (x, y, w, h), c in zip(boxes, cls):
            color = "#888888" if int(c) not in RAW_TO_YOLO else plt.cm.tab10(RAW_TO_YOLO[int(c)] / 10)
            rect = plt.Rectangle((x, y), w, h, fill=False, edgecolor=color, linewidth=1.8)
            ax.add_patch(rect)
            name = YOLO_NAMES[RAW_TO_YOLO[int(c)]] if int(c) in RAW_TO_YOLO else SMD_CLASSES.get(int(c), "?")
            ax.text(
                x, max(0, y - 6), name, color="white", fontsize=8, fontweight="bold",
                bbox=dict(facecolor=color, edgecolor="none", alpha=0.85, pad=1.5),
            )
        ax.set_title(f"{tag}  |  {stem}  frame {best_f}", fontsize=11)
        ax.axis("off")
    fig.suptitle("SMD 样例：三种子集 / 采集条件与原始检测框（1920×1080）", fontsize=15)
    out = FIG / "fig01_smd_samples.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def make_overview_figure(summary: dict, df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), layout="constrained")

    # (a) 各子集视频数量（已标注 / 未标注）
    ax = axes[0, 0]
    labels = [f"{SUBSET_NAMES_ZH[s]}\n({s})" for s in SUBSETS]
    ann = [summary["subsets"][s]["videos_annotated"] for s in SUBSETS]
    unann = [summary["subsets"][s]["videos_unannotated"] for s in SUBSETS]
    xpos = np.arange(len(SUBSETS))
    b1 = ax.bar(xpos, ann, color="#2b6cb0", label="有检测/跟踪标注")
    b2 = ax.bar(xpos, unann, bottom=ann, color="#cbd5e0", label="仅视频（无标注）")
    ax.set_xticks(xpos, labels)
    ax.set_ylabel("视频数")
    ax.set_title("(a) 各子集视频数量：81 个原始视频，63 个有标注")
    ax.legend(fontsize=9)
    for i, (a, u) in enumerate(zip(ann, unann)):
        ax.text(i, a + u + 0.6, f"{a}+{u}", ha="center", fontsize=9)
    ax.set_ylim(0, max(np.array(ann) + np.array(unann)) * 1.18)
    ax.grid(axis="y", alpha=0.25)

    # (b) 7 类框数
    ax = axes[0, 1]
    names = YOLO_NAMES
    counts = [summary["yolo_class_counts"][n] for n in names]
    order = np.argsort(counts)
    ax.barh(
        [f"{names[i]}（{YOLO_NAMES_ZH[names[i]]}）" for i in order],
        [counts[i] for i in order],
        color="#dd6b20",
    )
    ax.set_xscale("log")
    ax.set_xlabel("检测框数（对数坐标）")
    ax.set_title("(b) 5 类水面目标框数：明显长尾")
    for i, c in zip(range(len(order)), [counts[i] for i in order]):
        ax.text(c * 1.08, i, str(c), va="center", fontsize=8)
    ax.grid(axis="x", alpha=0.25)

    # (c) 轨迹长度分布
    ax = axes[1, 0]
    track_lens = []
    for r in df.itertuples():
        tr = parse_track_gt(SMD_RAW / r.subset / "TrackGT" / f"{r.video}_TrackGT.mat")
        track_lens.extend(len(t["frames"]) for t in tr)
    ax.hist(track_lens, bins=np.arange(0, max(track_lens) + 20, 20), color="#2f855a", alpha=0.85)
    ax.axvline(np.median(track_lens), color="#c53030", ls="--", label=f"中位数 {np.median(track_lens):.0f} 帧")
    ax.set_xlabel("每条轨迹有效帧数（30 fps 原始帧）")
    ax.set_ylabel("轨迹数")
    ax.set_title("(c) TrackGT 轨迹长度分布")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)

    # (d) 每帧物体数分布
    ax = axes[1, 1]
    keys = sorted(int(k) for k in summary["objects_per_gt_frame_hist"])
    hist = [summary["objects_per_gt_frame_hist"][str(k)] for k in keys]
    disp_keys = [str(k) if k <= 4 else "5+" for k in keys]
    merged = {}
    for k, h in zip(keys, hist):
        kk = str(k) if k <= 4 else "5+"
        merged[kk] = merged.get(kk, 0) + h
    xs = [k for k in ["0", "1", "2", "3", "4", "5+"] if k in merged]
    ax.bar(xs, [merged[k] for k in xs], color="#805ad5", alpha=0.85)
    ax.set_xlabel("单帧目标数")
    ax.set_ylabel("帧数")
    ax.set_title("(d) 每帧目标数分布（全部有标注帧）")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("SMD 数据体检总览（63 个有标注视频）", fontsize=15)
    out = FIG / "fig02_smd_overview.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def main() -> None:
    summary, df = collect()
    with open(RES / "eda_smd.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    df.to_csv(RES / "smd_videos.csv", index=False)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    make_sample_figure(df)
    make_overview_figure(summary, df)


if __name__ == "__main__":
    main()