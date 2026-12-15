"""
数据核查：检查地震图像与标签掩膜是否对得上，并输出三联图。

校核三件事：
  1. 每张 inline 图与同名 mask 尺寸是否一致
  2. 标签是否为深度条带（逐列是否严格单调递增）
  3. 图像灰度分布是否正常（没有被 mask 反相、错位）

输出：results/00_数据核查.png
"""
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "results")
os.makedirs(OUT, exist_ok=True)

N_CLASS = 10


def load_pairs(kind="inline"):
    img_dir = os.path.join(RAW, "inlines" if kind == "inline" else "crosslines")
    mask_dir = os.path.join(RAW, "masks")
    pairs = []
    for m in sorted(glob.glob(os.path.join(mask_dir, f"{kind}_*_mask.png"))):
        num = int(re.search(rf"{kind}_(\d+)_mask", os.path.basename(m)).group(1))
        img = None
        for ext in (".tiff", ".tif", ".png"):
            cand = os.path.join(img_dir, f"{kind}_{num}{ext}")
            if os.path.exists(cand):
                img = cand
                break
        if img:
            pairs.append((num, img, m))
    return pairs


def col_monotonic(mask):
    """逐列检查类别是否自上而下严格递增（即是否为纯深度条带）。"""
    ok = 0
    n = 0
    for j in range(0, mask.shape[1], 10):
        col = mask[:, j]
        seq = [col[0]] + [col[i] for i in range(1, len(col)) if col[i] != col[i - 1]]
        n += 1
        if all(seq[i] < seq[i + 1] for i in range(len(seq) - 1)):
            ok += 1
    return ok / max(n, 1)


def main():
    pairs = load_pairs("inline")
    print(f"[1] 配对成功: {len(pairs)} 对 inline")
    if not pairs:
        raise SystemExit("没有找到配对，先确认 data/raw/inlines 和 data/raw/masks 是否存在")

    # 尺寸一致性
    bad = []
    for num, ip, mp in pairs:
        a = Image.open(ip).size
        b = Image.open(mp).size
        if a != b:
            bad.append((num, a, b))
    print(f"[2] 尺寸不一致: {len(bad)} 处 {bad[:3]}")

    # 单调性抽样
    mono = [col_monotonic(np.array(Image.open(mp))) for _, _, mp in pairs[::100]]
    print(f"[3] 深度条带单调比例: {np.mean(mono):.1%}（{len(mono)} 张抽样）")

    # 灰度范围
    num0, ip0, mp0 = pairs[len(pairs) // 2]
    img = np.array(Image.open(ip0))
    msk = np.array(Image.open(mp0))
    print(f"[4] 样本 inline_{num0}: img {img.shape} {img.dtype} "
          f"范围[{img.min()}, {img.max()}] 均值{img.mean():.1f}")
    print(f"    mask {msk.shape} 类别 {np.unique(msk).tolist()}")

    # 画图
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    axes[0].imshow(img, cmap="seismic", aspect="auto",
                   vmin=np.percentile(img, 1), vmax=np.percentile(img, 99))
    axes[0].set_title(f"Seismic amplitude  inline_{num0}", fontsize=11)
    axes[0].set_xlabel("crossline");  axes[0].set_ylabel("time sample")

    im = axes[1].imshow(msk, cmap="tab10", vmin=-0.5, vmax=9.5, aspect="auto")
    axes[1].set_title(f"Label mask  ({N_CLASS} facies)", fontsize=11)
    axes[1].set_xlabel("crossline");  axes[1].set_ylabel("time sample")
    cb = fig.colorbar(im, ax=axes[1], fraction=0.03)
    cb.set_label("facies id")

    axes[2].imshow(img, cmap="gray", aspect="auto",
                   vmin=np.percentile(img, 1), vmax=np.percentile(img, 99))
    edge = np.zeros_like(msk, dtype=bool)
    edge[:, :] = np.abs(np.diff(msk.astype(int), axis=0, prepend=msk[:1])) > 0
    axes[2].imshow(np.ma.masked_where(~edge, edge), cmap="autumn", aspect="auto")
    axes[2].set_title("Horizon boundaries overlaid", fontsize=11)
    axes[2].set_xlabel("crossline");  axes[2].set_ylabel("time sample")

    fig.suptitle(f"Data check — inline_{num0}  (shape {img.shape})", fontsize=13)
    fig.tight_layout()
    out = os.path.join(OUT, "00_数据核查.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"[5] 已保存 {out}")

    # 类别占比
    print("\n[6] 各类占比（该样本）:")
    for k in range(N_CLASS):
        print(f"    facies {k}: {(msk == k).mean():6.2%}")


if __name__ == "__main__":
    main()
