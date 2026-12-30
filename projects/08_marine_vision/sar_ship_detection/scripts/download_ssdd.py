#!/usr/bin/env python3
"""多线程分段下载 SSDD.zip（GitHub Release 镜像，支持断点续传）。

用法：
    python download_ssdd.py [--out data/raw/SSDD.zip] [--threads 8]

优先走 gh-proxy.com 镜像；若镜像失败会重试。每个分段用 curl 的 Range 下载并
在失败后从已下载字节继续，全部完成后按顺序拼接并校验总大小。
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import subprocess
import sys
import time
from pathlib import Path

ORIGIN = "https://github.com/ZJ-Song-Lab/SAR-datasets/releases/download/v1.0/SSDD.zip"
MIRRORS = [
    "https://gh-proxy.com/" + ORIGIN,
    "https://ghproxy.net/" + ORIGIN,
    ORIGIN,
]
TOTAL = 92449720  # 字节，来自 Release 的 content-length


def head_size(url: str) -> int | None:
    try:
        out = subprocess.check_output(
            ["curl", "-sIL", "--max-time", "25", "-r", "0-0", url],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return None
    size = None
    for line in out.splitlines():
        low = line.lower()
        if low.startswith("content-range:") and "/" in line:
            try:
                size = int(line.rsplit("/", 1)[-1].strip())
            except ValueError:
                pass
        elif low.startswith("content-length:"):
            try:
                size = max(size or 0, int(line.split(":", 1)[1].strip()))
            except ValueError:
                pass
    return size


def fetch_part(url: str, part: Path, start: int, end: int, idx: int) -> bool:
    want = end - start + 1
    attempt = 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        if have >= want:
            return True
        attempt += 1
        if attempt > 12:
            print(f"[part {idx}] 失败：{have}/{want}", flush=True)
            return False
        cur_start = start + have
        cmd = [
            "curl", "-sS", "-L", "--fail",
            "--connect-timeout", "20", "--max-time", "180",
            "-r", f"{cur_start}-{end}",
            "-o", str(part),
            url,
        ]
        # 用 -C - 不适合带 Range 的分段，改为手动追加：curl 直接覆盖会丢进度，
        # 因此先下到临时文件再追加。
        tmp = part.with_suffix(part.suffix + f".tmp{idx}")
        cmd[cmd.index("-o") + 1] = str(tmp)
        try:
            r = subprocess.run(cmd, capture_output=True, text=True)
            if tmp.exists() and tmp.stat().st_size > 0:
                with open(part, "ab") as fo, open(tmp, "rb") as fi:
                    fo.write(fi.read())
                tmp.unlink(missing_ok=True)
            else:
                print(f"[part {idx}] attempt {attempt} 无数据：{r.stderr.strip()[:120]}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[part {idx}] attempt {attempt} 异常：{e}", flush=True)
        time.sleep(1.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/SSDD.zip")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size == TOTAL:
        print(f"已存在完整文件：{out} ({TOTAL} bytes)")
        return 0

    url = None
    total = TOTAL
    for m in MIRRORS:
        sz = head_size(m)
        print(f"探测 {m[:70]}... -> {sz}", flush=True)
        if sz and sz > 1_000_000:
            url, total = m, sz
            break
    if url is None:
        print("所有镜像都不可用")
        return 1

    n = args.threads
    chunk = (total + n - 1) // n
    parts = []
    jobs = []
    with cf.ThreadPoolExecutor(max_workers=n) as ex:
        for i in range(n):
            start = i * chunk
            end = min(total - 1, (i + 1) * chunk - 1)
            p = out.with_suffix(f".zip.part{i:02d}")
            parts.append(p)
            jobs.append(ex.submit(fetch_part, url, p, start, end, i))
        ok = all(j.result() for j in jobs)

    if not ok:
        print("存在未完成分段，可重跑续传")
        return 2

    tmp_out = out.with_suffix(".zip.assembling")
    with open(tmp_out, "wb") as fo:
        for p in parts:
            with open(p, "rb") as fi:
                while True:
                    buf = fi.read(1 << 20)
                    if not buf:
                        break
                    fo.write(buf)
    size = tmp_out.stat().st_size
    if size != total:
        print(f"拼接后大小不符：{size} != {total}")
        return 3
    tmp_out.replace(out)
    for p in parts:
        p.unlink(missing_ok=True)
    print(f"完成：{out} ({size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())