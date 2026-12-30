#!/usr/bin/env python3
"""合并 SSDD + HRSID 为混合训练集 → data/processed/mixed_hbb（符号链接 + 前缀防重名）。

- train = SSDD train(812) ∪ HRSID train(3922) = 4734 张
- val   = SSDD val(116)   ∪ HRSID val(561)   = 677 张
- 测试集不合并：SSDD 官方 test 232 与 HRSID test 1121 仍分别做最终评估
- 文件名加前缀 ssdd__ / hrsid__，图片与标签同步改名，避免不同数据集的 stem 撞名
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SSDD = ROOT / "data" / "processed" / "ssdd_hbb"
HRSID = ROOT / "data" / "processed" / "hrsid_hbb"
OUT = ROOT / "data" / "processed" / "mixed_hbb"
SOURCES = [("ssdd", SSDD), ("hrsid", HRSID)]
SPLITS = ["train", "val"]


def _link(src: Path, dst: Path) -> None:
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    rel = os.path.relpath(src.resolve(), dst.parent)
    dst.symlink_to(rel)


def main() -> None:
    stats = {"sources": {}, "splits": {}}
    for split in SPLITS:
        img_out = OUT / "images" / split
        lbl_out = OUT / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        # 清掉旧的链接（仅限本脚本生成的目录内）
        for p in list(img_out.iterdir()) + list(lbl_out.iterdir()):
            if p.is_symlink():
                p.unlink()

        n_img = n_box = 0
        per_src = {}
        for tag, base in SOURCES:
            src_img = base / "images" / split
            src_lbl = base / "labels" / split
            stems = sorted(p.stem for p in src_img.glob("*.jpg"))
            s_img = s_box = 0
            for stem in stems:
                sp_img = src_img / f"{stem}.jpg"
                sp_lbl = src_lbl / f"{stem}.txt"
                if not sp_lbl.exists():
                    raise FileNotFoundError(f"missing label for {sp_img}")
                _link(sp_img, img_out / f"{tag}__{stem}.jpg")
                _link(sp_lbl, lbl_out / f"{tag}__{stem}.txt")
                s_img += 1
                s_box += sum(1 for ln in sp_lbl.read_text().splitlines() if len(ln.split()) == 5)
            per_src[tag] = {"images": s_img, "boxes": s_box}
            n_img += s_img
            n_box += s_box
        stats["splits"][split] = {"images": n_img, "boxes": n_box, **per_src}
        print(f"{split}: images={n_img} boxes={n_box}  {per_src}")

    yaml = OUT / "mixed.yaml"
    yaml.write_text(
        f"path: {OUT}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: ship\n"
    )
    (OUT / "mixed_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    print("yaml ->", yaml)


if __name__ == "__main__":
    main()