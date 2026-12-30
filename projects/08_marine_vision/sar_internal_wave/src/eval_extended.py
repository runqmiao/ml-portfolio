#!/usr/bin/env python3
"""内波项目 50→100 epoch 延长训练：对比图与失败样例复核（只读已生成结果）。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
RES = ROOT / "results"
RAW_IMG = ROOT / "data" / "raw" / "IW_Image"

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Arial Unicode MS", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"


def load_run_csv(name: str) -> pd.DataFrame:
    df = pd.read_csv(ROOT / f"results/runs/{name}/results.csv")
    df.columns = [c.strip() for c in df.columns]
    return df


def plot_comparison() -> None:
    base = load_run_csv("yolo11s_s1iw_640")
    ext = load_run_csv("yolo11s_s1iw_640_e100")
    eb = json.loads((RES / "eval_yolo11s_s1iw_640/eval_summary.json").read_text())["subsets"]
    ee = json.loads((RES / "eval_yolo11s_s1iw_640_e100/eval_summary.json").read_text())["subsets"]

    ep_base = base["epoch"].astype(int)
    ep_ext = ext["epoch"].astype(int) + int(ep_base.max())
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")

    # (a) 100 epoch 验证曲线
    ax = axes[0, 0]
    ax.plot(ep_base, base["metrics/mAP50-95(B)"], color="#2b6cb0", label="baseline mAP50-95")
    ax.plot(ep_ext, ext["metrics/mAP50-95(B)"], color="#2b6cb0", ls="--", label="E100 mAP50-95")
    ax.plot(ep_base, base["metrics/mAP50(B)"], color="#dd6b20", alpha=0.7, label="baseline mAP50")
    ax.plot(ep_ext, ext["metrics/mAP50(B)"], color="#dd6b20", ls="--", alpha=0.7, label="E100 mAP50")
    ax.axvline(50.5, color="gray", ls=":", lw=1.2)
    ax.text(51, 0.05, "续训起点", fontsize=8, color="gray")
    ax.set_xlabel("累计 epoch")
    ax.set_ylim(0, 1)
    ax.set_title("(a) YOLO 内部验证集 mAP（50 + 50 epoch）")
    ax.legend(fontsize=7.5, ncol=2)
    ax.grid(alpha=0.25)

    # (b) test 总体指标
    ax = axes[0, 1]
    metrics = ["AP50_95", "AP50", "AP75"]
    labels = ["AP@.5:.95", "AP50", "AP75"]
    x = np.arange(len(metrics)); w = 0.36
    vb = [eb["test_all"][m] for m in metrics]
    ve = [ee["test_all"][m] for m in metrics]
    b1 = ax.bar(x - w / 2, vb, w, label="baseline (50 ep)", color="#2b6cb0")
    b2 = ax.bar(x + w / 2, ve, w, label="E100 (50→100 ep)", color="#63b3ed")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.0)
    ax.set_title("(b) test 集 COCO 主指标（同一评估代码）")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # (c) 分层
    ax = axes[1, 0]
    keys = ["test_all", "test_single", "test_multi", "test_tall", "test_wide"]
    names = ["全部", "单内波", "多内波", "竖条", "横条"]
    x = np.arange(len(keys)); w = 0.36
    vb = [eb[k]["AP50_95"] for k in keys]
    ve = [ee[k]["AP50_95"] for k in keys]
    b1 = ax.bar(x - w / 2, vb, w, label="baseline", color="#2b6cb0")
    b2 = ax.bar(x + w / 2, ve, w, label="E100", color="#63b3ed")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 0.75)
    ax.set_ylabel("AP@.5:.95")
    ax.set_title("(c) test 分层 AP@.5:.95")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # (d) 评估口径敏感性
    ax = axes[1, 1]
    groups = ["YOLO内部 val", "YOLO内部 test", "COCO val", "COCO test"]
    vb = [0.4734, 0.5386, eb["val_all"]["AP50_95"], eb["test_all"]["AP50_95"]]
    ve = [0.5293, 0.5513, ee["val_all"]["AP50_95"], ee["test_all"]["AP50_95"]]
    x = np.arange(len(groups)); w = 0.36
    b1 = ax.bar(x - w / 2, vb, w, label="baseline 50 ep", color="#805ad5")
    b2 = ax.bar(x + w / 2, ve, w, label="E100", color="#b794f4")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 0.75)
    ax.set_ylabel("mAP50-95 / AP50-95")
    ax.set_title("(d) 口径敏感性：YOLO max_det=300 vs COCO maxDets=100")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("S1-IW-2023 延长训练（50→100 epoch）结果对比", fontsize=15)
    out = FIG / "fig08_e100_comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def plot_failure_cases_cpu(stems=("453", "742", "465", "739"), conf: float = 0.25) -> None:
    """CPU 推理（避免与其它 MPS 任务并发），对比 baseline 与 E100 在同一批失败样例上的表现。"""
    from ultralytics import YOLO

    d = json.loads((ROOT / "data/raw/Annotation/instances_test.json").read_text())
    ann_by_stem = {}
    for im in d["images"]:
        ann_by_stem[Path(im["file_name"]).stem] = [a for a in d["annotations"] if a["image_id"] == im["id"]]

    models = {
        "baseline (50 ep)": str(ROOT / "results/runs/yolo11s_s1iw_640/weights/best.pt"),
        "E100 (50→100 ep)": str(ROOT / "results/runs/yolo11s_s1iw_640_e100/weights/best.pt"),
    }
    paths = [str(RAW_IMG / f"{s}.jpg") for s in stems]
    preds = {}
    for name, w in models.items():
        m = YOLO(w)
        rs = m.predict(source=paths, imgsz=640, conf=conf, iou=0.7, device="cpu", verbose=False)
        preds[name] = rs

    fig, axes = plt.subplots(2, 4, figsize=(17, 8.4), layout="constrained")
    for col, s in enumerate(stems):
        for row, name in enumerate(models):
            ax = axes[row, col]
            r = preds[name][col]
            ax.imshow(Image.open(RAW_IMG / f"{s}.jpg").convert("RGB"))
            for a in ann_by_stem[s]:
                x, y, w, h = a["bbox"]
                ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="#22c55e", lw=2.0, ls="--"))
            n_pred = 0
            if r.boxes is not None and len(r.boxes):
                xyxy = r.boxes.xyxy.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                n_pred = len(confs)
                for (x1, y1, x2, y2), c in zip(xyxy, confs):
                    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="#ef4444", lw=2.0))
                    ax.text(x1 + 3, max(y1 - 5, 14), f"{c:.2f}", color="#ffdd00", fontsize=8)
            ax.set_title(f"{name}\n{s}.jpg · GT {len(ann_by_stem[s])} · 预测 {n_pred}", fontsize=9.5)
            ax.axis("off")
    fig.suptitle(f"失败样例复核（conf≥{conf}；绿虚线=GT，红实线=预测）", fontsize=14)
    out = FIG / "fig09_e100_failure_cases.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    plot_comparison()
    plot_failure_cases_cpu()