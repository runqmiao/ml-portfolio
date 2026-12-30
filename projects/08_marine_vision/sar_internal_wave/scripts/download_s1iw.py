#!/usr/bin/env python3
"""Parallel, resumable downloader for S1-IW-2023 IW_Image.zip from Zenodo.

Zenodo single-connection speed from this network is ~25-40 KB/s; this script
splits the file into fixed-size ranges and downloads them concurrently, then
assembles and verifies the final archive.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import sys
import time
import urllib.request

URL = "https://zenodo.org/api/records/11090328/files/IW_Image.zip/content"
TOTAL_SIZE = 464_254_883  # bytes, from Zenodo API
DEFAULT_OUT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw", "IW_Image.zip"))


def fetch_range(url: str, start: int, end: int, dest: str, retries: int = 5) -> None:
    expected = end - start + 1
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            if len(data) != expected:
                raise IOError(f"short read: got {len(data)}, expected {expected}")
            with open(dest, "wb") as f:
                f.write(data)
            return
        except Exception as exc:  # noqa: BLE001
            if attempt == retries:
                raise
            print(f"[retry {attempt}/{retries}] range {start}-{end}: {exc}", flush=True)
            time.sleep(2 * attempt)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--chunk-mb", type=int, default=4)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    chunk = args.chunk_mb * 1024 * 1024
    parts_dir = os.path.join(os.path.dirname(args.out), "parts_iw_image")
    os.makedirs(parts_dir, exist_ok=True)

    ranges = []
    for start in range(0, TOTAL_SIZE, chunk):
        end = min(start + chunk - 1, TOTAL_SIZE - 1)
        ranges.append((start, end, os.path.join(parts_dir, f"part_{start:012d}")))

    def task(item):
        start, end, dest = item
        if os.path.exists(dest) and os.path.getsize(dest) == end - start + 1:
            return start, end, True
        fetch_range(URL, start, end, dest)
        return start, end, False

    t0 = time.time()
    done_bytes = 0
    pending = len(ranges)
    failed = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(task, item): item for item in ranges}
        for fut in cf.as_completed(futs):
            start, end, cached = fut.result() if not fut.exception() else (None, None, None)
            if fut.exception():
                failed.append((futs[fut], repr(fut.exception())))
                continue
            pending -= 1
            done_bytes += end - start + 1
            if cached:
                continue
            if pending % 10 == 0 or pending == 0:
                elapsed = time.time() - t0
                speed = done_bytes / elapsed if elapsed > 0 else 0
                print(
                    f"parts left={pending}/{len(ranges)}  "
                    f"{done_bytes / 1024 ** 2:.1f}/{TOTAL_SIZE / 1024 ** 2:.1f} MB  "
                    f"avg={speed / 1024:.0f} KB/s  elapsed={elapsed:.0f}s",
                    flush=True,
                )

    if failed:
        print("FAILED ranges:", flush=True)
        for item, err in failed:
            print(" ", item, err, flush=True)
        return 1

    # Assemble in order
    tmp_out = args.out + ".assembling"
    with open(tmp_out, "wb") as out:
        for start, end, dest in ranges:
            with open(dest, "rb") as f:
                out.write(f.read())
    size = os.path.getsize(tmp_out)
    if size != TOTAL_SIZE:
        print(f"size mismatch: {size} != {TOTAL_SIZE}", flush=True)
        return 1
    os.replace(tmp_out, args.out)
    print(f"done: {args.out} ({size} bytes) in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())