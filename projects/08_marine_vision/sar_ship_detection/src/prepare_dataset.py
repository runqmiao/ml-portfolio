#!/usr/bin/env python3
"""从原始 SSDD 目录整理 YOLO HBB 检测数据集（符号链接，不复制图片）。

原始压缩包里的目录语义（已通过文件名集合核对）：
- images/train 有 1160 张 = 官方 train(928) + 官方 test(232)，是一个混在一起的图片池
- images/val   = 官方 test 的 232 张（= images/test_YUANLAI）
- images/test  = 官方 test 中的近岸 46 张（= images/JPEGImages_test_inshore）
- images/test_OFF = 官方 test 中的远海 186 张（= images/JPEGImages_test_offshore）
- labels/train  = 官方 train(928) 的 OBB 标注（9 列）
- labels_hbb/train = 全部 1160 张的 HBB 标注（5 列）
- labels_hbb/val   = 官方 test(232) 的 HBB 标注

本脚本：
1. 用 labels/train 的 928 个 stem 作为官方 train，按 seed=42 切 812/116 做 train/val
   （官方 test 232 张保持不动，只在最后报数）；
2. 把 HBB 图片与标注以相对符号链接放到 data/processed/ssdd_hbb/；
3. 生成 ssdd.yaml 与 splits.json（含 md5 去重检查）。
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "SSDD"
OUT = ROOT / "data" / "processed" / "ssdd_hbb"
SEED = 42
VAL_RATIO = 0.125  # 928 -> 116 val


def stems(d: Path, suffix: str = ".jpg") -> set[str]:
    return {p.stem for p in d.glob(f"*{suffix}")}


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(os.path.relpath(src, dst.parent), dst)


def main() -> None:
    img_pool = stems(RAW / "images" / "train")
    test_stems = stems(RAW / "images" / "val")
    inshore = stems(RAW / "images" / "test")
    offshore = stems(RAW / "images" / "test_OFF")
    train_stems = stems(RAW / "labels" / "train", ".txt")

    assert len(img_pool) == 1160, len(img_pool)
    assert len(test_stems) == 232 and test_stems <= img_pool
    assert len(inshore) == 46 and len(offshore) == 186
    assert inshore | offshore == test_stems and not (inshore & offshore)
    assert len(train_stems) == 928 and train_stems | test_stems == img_pool

    official_train = sorted(train_stems)
    rng = random.Random(SEED)
    rng.shuffle(official_train)
    n_val = round(len(official_train) * VAL_RATIO)  # 116
    val_stems = sorted(official_train[:n_val])
    fit_stems = sorted(official_train[n_val:])
    print(f"train={len(fit_stems)} val={len(val_stems)} test={len(test_stems)} "
          f"(inshore={len(inshore)}, offshore={len(offshore)})")

    # md5 去重检查
    hashes: dict[str, list[str]] = {}
    for s in sorted(img_pool):
        hashes.setdefault(md5(RAW / "images" / "train" / f"{s}.jpg"), []).append(s)
    dups = {k: v for k, v in hashes.items() if len(v) > 1}
    print(f"exact duplicate groups: {len(dups)}")

    if OUT.exists():
        shutil.rmtree(OUT)
    splits = {
        "train": fit_stems,
        "val": val_stems,
        "test": sorted(test_stems),
        "test_inshore": sorted(inshore),
        "test_offshore": sorted(offshore),
    }
    for split, names in splits.items():
        for s in names:
            src_img = RAW / "images" / "train" / f"{s}.jpg"
            src_lbl = RAW / "labels_hbb" / "train" / f"{s}.txt"
            if not src_lbl.exists():
                raise FileNotFoundError(src_lbl)
            link(src_img, OUT / "images" / split / f"{s}.jpg")
            link(src_lbl, OUT / "labels" / split / f"{s}.txt")

    # 训练时用 train 内部切出的 val 选 best.pt；官方 test 只在最后报数
    yaml_text = (
        f"path: {OUT}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: ship\n"
    )
    (OUT / "ssdd.yaml").write_text(yaml_text)
    (OUT / "splits.json").write_text(json.dumps({
        "seed": SEED, "val_ratio": VAL_RATIO,
        "counts": {k: len(v) for k, v in splits.items()},
        "duplicate_groups": dups,
        "splits": splits,
    }, ensure_ascii=False, indent=1))
    print("written:", OUT)


if __name__ == "__main__":
    main()