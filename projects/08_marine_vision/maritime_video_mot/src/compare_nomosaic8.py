#!/usr/bin/env python3
"""对比 SMD 基线（YOLO11s 640）与关闭 mosaic 续训 8 轮（nomosaic8）的检测/跟踪结果。

产出：
    results/threshold_analysis_nomosaic8.json
    figures/fig09_smd_nomosaic8_comparison.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval_detection import load_gt  # noqa: E402
from visualize import threshold_analysis  # noqa: E402

RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Arial Unicode MS", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"

BASE_DET = RES / "eval_yolo11s_smd_640" / "eval_summary.json"
NEW_DET = RES / "eval_yolo11s_smd_640_nomosaic8" / "eval_summary.json"
BASE_TRK = RES / "tracking_eval.json"
NEW_TRK = RES / "nomosaic8" / "tracking_eval.json"
BASE_TH = RES / "threshold_analysis.json"
NEW_TH = RES / "threshold_analysis_nomosaic8.json"

C_BASE = "#4C78A8"
C_NEW = "#F58518"
CLASS_ZH = {
    "vessel": "vessel 船",
    "ferry": "ferry 渡轮",
    "small_boat": "small_boat 小艇",
    "speed_boat": "speed_boat 快艇",
    "buoy": "buoy 浮标",
}


def ensure_threshold() -> dict:
    if NEW_TH.exists():
        return json.loads(NEW_TH.read_text())
    gt, _ = load_gt("test")
    preds = json.loads((RES / "eval_yolo11s_smd_640_nomosaic8" / "preds_test.json").read_text())
    th = threshold_analysis(preds, gt)
    NEW_TH.write_text(json.dumps(th, ensure_ascii=False, indent=2))
    return th


def main() -> None:
    bd = json.loads(BASE_DET.read_text())["subsets"]
    nd = json.loads(NEW_DET.read_text())["subsets"]
    bt = json.loads(BASE_TRK.read_text())["trackers"]
    nt = json.loads(NEW_TRK.read_text())["trackers"]
    bth = json.loads(BASE_TH.read_text())
    nth = ensure_threshold()

    fig = plt.figure(figsize=(14, 9.5), layout="constrained")
    gs = fig.add_gridspec(2, 2)
    labels = ["AP50-95", "AP50", "AP75", "AR100"]
    keys = ["AP50_95", "AP50", "AP75", "AR@100"]
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(4)
    w = 0.2
    bars = []
    for j, (sub, prefix) in enumerate([("test_all", "5类"), ("test_agnostic", "类无关")]):
        bv = [bd[sub][k] for k in keys]
        nv = [nd[sub][k] for k in keys]
        bars.append(ax.bar(x - 1.5 * w + j * 2 * w, bv, w, color=C_BASE if j == 0 else "#8FB3D9",
                           label=f"基线 {prefix}"))
        bars.append(ax.bar(x - 0.5 * w + j * 2 * w, nv, w, color=C_NEW if j == 0 else "#F7B96A",
                           label=f"nomosaic8 {prefix}"))
    for rects in bars:
        for r in rects:
            h = r.get_height()
            ax.text(r.get_x() + r.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 0.92)
    ax.set_title("(a) test 检测指标：5 类 vs 类别无关")
    ax.set_ylabel("指标值")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7, ncol=2, loc="upper left")

    ax = fig.add_subplot(gs[0, 1])
    for th, lab, col in [(bth, "基线", C_BASE), (nth, "nomosaic8", C_NEW)]:
        conf = [r["conf"] for r in th["micro"]]
        f1 = [r["f1"] for r in th["micro"]]
        ax.plot(conf, f1, marker="o", ms=3, color=col, label=lab)
        best = th["best_f1"]
        ax.scatter([best["conf"]], [best["f1"]], color=col, s=40, zorder=5)
        ax.annotate(f"{best['f1']:.3f}@{best['conf']:.2f}", (best["conf"], best["f1"]),
                    textcoords="offset points", xytext=(6, -12 if col == C_BASE else 8),
                    fontsize=8, color=col)
    ax.set_title("(b) test 阈值扫描：micro F1")
    ax.set_xlabel("置信度阈值 conf")
    ax.set_ylabel("F1（IoU=0.5）")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[1, 0])
    classes = ["vessel", "small_boat", "speed_boat", "ferry", "buoy"]
    x = np.arange(len(classes))
    w = 0.36
    bv = [bd["test_all"]["per_class"][c]["AP50"] for c in classes]
    nv = [nd["test_all"]["per_class"][c]["AP50"] for c in classes]
    rb = ax.bar(x - w / 2, bv, w, color=C_BASE, label="基线")
    rn = ax.bar(x + w / 2, nv, w, color=C_NEW, label="nomosaic8")
    for rects in (rb, rn):
        for r in rects:
            h = r.get_height()
            ax.text(r.get_x() + r.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([CLASS_ZH[c] for c in classes])
    ax.set_ylim(0, 0.66)
    ax.set_title("(c) test 每类 AP50（长尾与类间混淆仍是短板）")
    ax.set_ylabel("AP50")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[1, 1])
    groups = ["ByteTrack\nMOTA", "ByteTrack\nIDF1", "BoT-SORT\nMOTA", "BoT-SORT\nIDF1"]
    bv = [bt["bytetrack"]["aggregate"]["MOTA"], bt["bytetrack"]["aggregate"]["IDF1"],
          bt["botsort"]["aggregate"]["MOTA"], bt["botsort"]["aggregate"]["IDF1"]]
    nv = [nt["bytetrack"]["aggregate"]["MOTA"], nt["bytetrack"]["aggregate"]["IDF1"],
          nt["botsort"]["aggregate"]["MOTA"], nt["botsort"]["aggregate"]["IDF1"]]
    x = np.arange(len(groups))
    rb = ax.bar(x - w / 2, bv, w, color=C_BASE, label="基线")
    rn = ax.bar(x + w / 2, nv, w, color=C_NEW, label="nomosaic8")
    for rects in (rb, rn):
        for r in rects:
            h = r.get_height()
            ax.text(r.get_x() + r.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=8)
    ax.set_ylim(0, 0.68)
    ax.set_title("(d) 跟踪汇总（IDSW：BT 80→111，BS 71→100）")
    ax.set_ylabel("指标值")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    fig.suptitle("SMD：基线 vs 关闭 mosaic 续训 8 轮（nomosaic8）", fontsize=13)
    out = FIG / "fig09_smd_nomosaic8_comparison.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()