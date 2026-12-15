# -*- coding: utf-8 -*-
"""100_loo.py —— 留一断面验证（Leave-One-Section-Out）。

自动发现 data/ml/*.npz 里的算例，逐个做"用其余全部算例训练、用该算例验证"，
最后汇总成表和图。

用法：100_loo.py [--epochs 80] [--norm sample] [--names 前缀过滤]
"""
import os, sys, glob, json, subprocess, argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
R = os.path.join(PROJ, "results")
PY = sys.executable

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=80)
ap.add_argument("--norm", default="sample")
ap.add_argument("--names", default="", help="只跑文件名含该子串的算例")
a = ap.parse_args()

cases = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(PROJ, "data/ml", "*.npz")))
if a.names:
    cases = [c for c in cases if a.names in c]
per = [("k1", 23.9345) if "k1" in c else ("m2", 12.4206) for c in cases]
spec = ",".join("%s:%.4f" % (c, 23.9345 if "k1" in c else 12.4206) for c in cases)
print("算例 %d 个：%s" % (len(cases), ", ".join(cases)))

rows = []
for i, c in enumerate(cases):
    keep = [j for j in range(len(cases)) if j != i]
    if not keep:
        continue
    tag = "loo_" + c.replace("schism_2dv_", "")
    cmd = [PY, os.path.join(PROJ, "scripts", "97_multi_case.py"),
           "--tag", tag, "--cases", spec, "--norm", a.norm, "--epochs", str(a.epochs),
           "--train", ",".join(str(j) for j in keep), "--test", str(i)]
    out = subprocess.run(cmd, capture_output=True, text=True)
    line = [l for l in out.stdout.splitlines() if "相对L2" in l]
    print("留出 %-28s %s" % (c, line[0] if line else out.stderr.strip().splitlines()[-1:]))
    if line:
        m = json.load(open(os.path.join(R, "metrics_%s.json" % tag)))
        rows.append({"case": c, "tag": tag, "relL2": m["relL2"], "relL2_base": m["relL2_base"],
                     "rmse": m["rmse"], "rmse_base": m["rmse_base"],
                     "rmse_nb": m["rmse_nb"], "rmse_nb_base": m["rmse_nb_base"]})

if rows:
    json.dump(rows, open(os.path.join(R, "loo_summary.json"), "w"), indent=1)
    lab = [r["case"].replace("schism_2dv_", "") for r in rows]
    x = np.arange(len(rows)); w = 0.36
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(rows)), 3.4))
    ax.bar(x - w / 2, [100 * r["relL2"] for r in rows], w, color="#4878a8", label="U-Net")
    ax.bar(x + w / 2, [100 * r["relL2_base"] for r in rows], w, color="0.65", label="双线性基线")
    ax.set_xticks(x); ax.set_xticklabels(lab, rotation=15, fontsize=9)
    ax.set_ylabel("相对 L2 / %"); ax.legend(fontsize=8)
    ax.set_title("留一断面验证（其余算例训练）", fontsize=10)
    for i, r in enumerate(rows):
        ax.text(x[i] - w / 2, 100 * r["relL2"] + 0.5, "%.2f" % (100 * r["relL2"]), ha="center", fontsize=8)
        ax.text(x[i] + w / 2, 100 * r["relL2_base"] + 0.5, "%.1f" % (100 * r["relL2_base"]),
                ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(R, "loo.png"), dpi=150, bbox_inches="tight")
    fig.savefig(os.path.join(R, "loo.pdf"), bbox_inches="tight")
    print("平均相对 L2 %.2f%%（基线 %.2f%%）→ results/loo.png"
          % (100 * np.mean([r["relL2"] for r in rows]), 100 * np.mean([r["relL2_base"] for r in rows])))
