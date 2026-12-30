#!/usr/bin/env python3
"""多线程 Range 下载 Singapore Maritime Dataset（Kaggle 公开直链，无需登录）。

示例：
  python scripts/download_smd.py --out data/raw/smd.zip --workers 16

说明：
- Kaggle 的 /api/v1/datasets/download/<owner>/<dataset> 会 302 到 GCS 签名 URL，
  支持 Range；单连接约 2 MB/s，用 16 线程分块（32 MB/块）加速。
- 先发 Range 0-0 拿到真实总字节数（Content-Range），再预分配文件、并行 pwrite。
- 下完校验文件大小并打开 zip 列出条目数；解压用 unzip（脚本不自动解压）。
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/mmichelli/singapore-maritime-dataset"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"


def resolve_url_and_size(url: str, timeout: int = 30) -> tuple[str, int]:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        final_url = resp.geturl()
        cr = resp.headers.get("Content-Range", "")
        resp.read()
    if "/" in cr:
        total = int(cr.split("/")[-1])
    else:
        raise RuntimeError(f"无法解析 Content-Range: {cr!r}")
    return final_url, total


def fetch_chunk(url: str, start: int, end: int, attempts: int = 6) -> bytes:
    expected = end - start + 1
    last_err: Exception | None = None
    for k in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=90) as resp:
                buf = bytearray()
                while True:
                    block = resp.read(1 << 20)
                    if not block:
                        break
                    buf.extend(block)
            if len(buf) != expected:
                raise IOError(f"short read {len(buf)} != {expected}")
            return bytes(buf)
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(min(2 ** k, 20))
    raise RuntimeError(f"chunk {start}-{end} failed: {last_err}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=KAGGLE_URL)
    ap.add_argument("--out", default="data/raw/smd.zip")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--chunk-mb", type=int, default=32)
    args = ap.parse_args()

    out = Path(args.out).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"resolving redirect...", flush=True)
    final_url, total = resolve_url_and_size(args.url)
    print(f"total bytes: {total:,} ({total / 1e9:.2f} GB); out: {out}", flush=True)

    if out.exists() and out.stat().st_size == total:
        print("file already exists with full size; skip download")
    else:
        chunk = args.chunk_mb * 1024 * 1024
        ranges = [(s, min(s + chunk - 1, total - 1)) for s in range(0, total, chunk)]
        print(f"{len(ranges)} chunks x {args.chunk_mb} MB, workers={args.workers}", flush=True)

        fd = os.open(out, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        os.ftruncate(fd, total)
        lock = threading.Lock()
        done = [0]
        t0 = time.time()

        def work(s: int, e: int) -> int:
            data = fetch_chunk(final_url, s, e)
            os.pwrite(fd, data, s)
            with lock:
                done[0] += len(data)
                pct = done[0] / total * 100
                if pct >= 100 or done[0] // (chunk * 2) != (done[0] - len(data)) // (chunk * 2):
                    el = time.time() - t0
                    print(f"  {pct:5.1f}%  {done[0]/1e9:5.2f}/{total/1e9:.2f} GB  "
                          f"{done[0]/1e6/max(el,1e-6):5.1f} MB/s  elapsed {el:5.0f}s", flush=True)
            return len(data)

        try:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(work, s, e) for s, e in ranges]
                for fut in as_completed(futs):
                    fut.result()
        finally:
            os.close(fd)

        got = out.stat().st_size
        print(f"done: {got:,} bytes in {time.time()-t0:.1f}s", flush=True)
        if got != total:
            raise SystemExit(f"size mismatch: {got} != {total}")

    with zipfile.ZipFile(out) as zf:
        names = zf.namelist()
        print(f"zip ok: {len(names)} entries, first 5: {names[:5]}")
        bad = zf.testzip()
        if bad is not None:
            raise SystemExit(f"zip CRC error: {bad}")
        print("zip CRC test passed")


if __name__ == "__main__":
    main()