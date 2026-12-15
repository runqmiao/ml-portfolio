"""
Figures for the stress test.

Reads
-----
    outputs/stress_test/stress_results_width.csv     per-run sweep results
    outputs/stress_test/interp_baseline_sweep.json   interpolation baseline

Writes
------
    assets/stress_curve.png

Three panels, each answering one question:

    A  held-out RMSE vs data-free gap width  -- where does the correction stop
       paying off? (mean over seeds, whiskers = 1 std; per-seed dots overlay)
    B  gap penalty (held-out RMSE / training-column RMSE) vs width -- how much
       accuracy is lost purely because the column was not observed
    C  seed spread -- if the whiskers are wide, a single-seed number is not a
       result

Usage
-----
    python scripts/09_stress_plot.py
"""
from __future__ import annotations

import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTDIR = os.path.join(ROOT, "outputs", "stress_test")

COLORS = {"mlp": "#1f77b4", "siren": "#d62728"}
LABELS = {"mlp": "MLP", "siren": "SIREN"}


def load_runs() -> list[dict]:
    rows: list[dict] = []
    for f in glob.glob(os.path.join(OUTDIR, "stress_results_width.csv")):
        with open(f, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["axis"] != "width":
                    continue
                rows.append({
                    "width": int(float(r["section_width"])),
                    "model": r["model"],
                    "seed": r["seed"],
                    "rmse_lin": float(r["rmse_lin_held"]),
                    "rmse": float(r["rmse_pred_held"]),
                    "r2": float(r["r2_pred_held"]),
                    "gap": float(r["gap_penalty"]),
                })
    return rows


def load_interp() -> dict[int, dict]:
    path = os.path.join(OUTDIR, "interp_baseline_sweep.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    # 同一宽度可能有多条记录（非线性强度的那些格子），只保留基线 epsilon 的那条
    out: dict[int, dict] = {}
    for d in data:
        if "e08" in d["npz"] or "ideal_paired" in d["npz"]:
            out[int(d["gap_width"])] = d
    return out if out else {int(d["gap_width"]): d for d in data}


def main() -> None:
    runs = load_runs()
    if not runs:
        raise SystemExit("没有找到 stress_results_width.csv，先跑 06_stress_test.py --axis width")

    interp = load_interp()
    widths = sorted({r["width"] for r in runs})

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), layout="constrained")

    # ---- A: RMSE vs width ----
    ax = axes[0]
    for m in ("mlp", "siren"):
        mean, std = [], []
        for w in widths:
            v = [r["rmse"] for r in runs if r["width"] == w and r["model"] == m]
            mean.append(np.mean(v)); std.append(np.std(v, ddof=1) if len(v) > 1 else 0.0)
            ax.scatter([w] * len(v), v, s=14, color=COLORS[m], alpha=0.35, zorder=2)
        ax.errorbar(widths, mean, yerr=std, marker="o", color=COLORS[m],
                    lw=1.6, capsize=3, label=LABELS[m], zorder=3)

    lin = [np.mean([r["rmse_lin"] for r in runs if r["width"] == w]) for w in widths]
    ax.plot(widths, lin, "s--", color="#7f7f7f", lw=1.3, label="线性解（不校正）")

    if interp:
        iw = [w for w in widths if w in interp]
        ax.plot(iw, [interp[w]["interp"]["rmse"] for w in iw], "^:",
                color="#2ca02c", lw=1.5, label="残差直接插值")

    ax.set_xlabel("无数据断面间隔宽度（列）")
    ax.set_ylabel("留出断面 RMSE (m/s)")
    ax.set_title("A  间隙越宽，校正还剩多少价值")
    ax.set_yscale("log")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)

    # ---- B: gap penalty ----
    ax = axes[1]
    for m in ("mlp", "siren"):
        mean, std = [], []
        for w in widths:
            v = [r["gap"] for r in runs if r["width"] == w and r["model"] == m]
            mean.append(np.mean(v)); std.append(np.std(v, ddof=1) if len(v) > 1 else 0.0)
        ax.errorbar(widths, mean, yerr=std, marker="o", color=COLORS[m],
                    lw=1.6, capsize=3, label=LABELS[m])
    ax.axhline(1.0, color="#7f7f7f", ls="--", lw=1.0)
    ax.set_xlabel("无数据断面间隔宽度（列）")
    ax.set_ylabel("间隙惩罚 = 留出列 RMSE / 训练列 RMSE")
    ax.set_title("B  误差中有多少只因『这一列没观测』")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)

    # ---- C: seed spread ----
    ax = axes[2]
    for i, m in enumerate(("mlp", "siren")):
        for k, w in enumerate(widths):
            v = [r["rmse"] for r in runs if r["width"] == w and r["model"] == m]
            if not v:
                continue
            xs = np.full(len(v), k + (0.18 if i == 0 else -0.18))
            ax.scatter(xs, v, s=26, color=COLORS[m],
                       label=LABELS[m] if k == 0 else None, zorder=3)
            ax.plot([k - 0.3, k + 0.3], [np.mean(v)] * 2, color=COLORS[m],
                    lw=1.0, alpha=0.6)
    ax.set_xticks(range(len(widths)))
    ax.set_xticklabels([f"{w} 列" for w in widths])
    ax.set_yscale("log")
    ax.set_ylabel("每个种子的留出 RMSE (m/s)")
    ax.set_title("C  换一个随机种子，结果会差多少")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)

    out = os.path.join(ROOT, "assets", "stress_curve.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"已保存 {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC"]
    plt.rcParams["axes.unicode_minus"] = False
    main()
