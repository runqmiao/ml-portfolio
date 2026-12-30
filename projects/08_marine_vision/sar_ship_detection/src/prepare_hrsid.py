#!/usr/bin/env python3
"""整理 HRSID → data/processed/hrsid_hbb（符号链接 + YOLO 数据集 yaml）。"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "HRSID"
OUT = ROOT / "data" / "processed" / "hrsid_hbb"


def main() -> None:
    for kind in ["images", "labels"]:
        for split in ["train", "val", "test"]:
            src = RAW / kind / split
            dst = OUT / kind / split
            assert src.is_dir(), f"missing {src}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            rel = Path("..") / ".." / ".." / "raw" / "HRSID" / kind / split
            dst.symlink_to(rel)

    yaml = OUT / "hrsid.yaml"
    yaml.write_text(
        f"path: {OUT}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: ship\n"
    )
    for split in ["train", "val", "test"]:
        n_img = len(list((OUT / "images" / split).glob("*.jpg")))
        n_lab = len(list((OUT / "labels" / split).glob("*.txt")))
        print(f"{split}: images={n_img} labels={n_lab}")
    print("yaml ->", yaml)


if __name__ == "__main__":
    main()