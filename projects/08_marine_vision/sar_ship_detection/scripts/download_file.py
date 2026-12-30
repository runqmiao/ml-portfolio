#!/usr/bin/env python3
"""通用多线程 Range 下载脚本（GitHub 资产走 gh-proxy 镜像，支持断点续传）。

用法：
    python download_file.py --url <origin_url> --out path/to/file [--threads 6]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import subprocess
import sys
import time
from pathlib import Path


def head_size(url: str) -> int | None:
    try:
        out = subprocess.check_output(
            ["curl", "-sIL", "--max-time", "25", "-r", "0-0", url],
            text=True, stderr=subprocess.DEVNULL,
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
    for attempt in range(1, 15):
        have = part.stat().st_size if part.exists() else 0
        if have >= want:
            return True
        cur_start = start + have
        tmp = part.with_suffix(part.suffix + f".tmp{idx}")
        cmd = ["curl", "-sS", "-L", "--fail", "--connect-timeout", "20", "--max-time", "180",
               "-r", f"{cur_start}-{end}", "-o", str(tmp), url]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True)
            if tmp.exists() and tmp.stat().st_size > 0:
                with open(part, "ab") as fo, open(tmp, "rb") as fi:
                    fo.write(fi.read())
                tmp.unlink(missing_ok=True)
            else:
                print(f"[part {idx}] attempt {attempt} 无数据：{r.stderr.strip()[:100]}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[part {idx}] attempt {attempt} 异常：{e}", flush=True)
        time.sleep(1.0)
    print(f"[part {idx}] 失败：{have}/{want}", flush=True)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--no-mirror", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    urls = []
    if not args.no_mirror and args.url.startswith("https://github.com/"):
        urls.append("https://gh-proxy.com/" + args.url)
        urls.append("https://ghproxy.net/" + args.url)
    urls.append(args.url)

    url, total = None, None
    for u in urls:
        sz = head_size(u)
        print(f"探测 {u[:80]}... -> {sz}", flush=True)
        if sz and sz > 1000:
            url, total = u, sz
            break
    if url is None:
        print("没有可用链接")
        return 1
    if out.exists() and out.stat().st_size == total:
        print("已存在完整文件：", out)
        return 0

    n = max(1, min(args.threads, total // 500_000 or 1))
    chunk = (total + n - 1) // n
    parts, jobs = [], []
    with cf.ThreadPoolExecutor(max_workers=n) as ex:
        for i in range(n):
            start, end = i * chunk, min(total - 1, (i + 1) * chunk - 1)
            p = out.with_suffix(out.suffix + f".part{i:02d}")
            parts.append(p)
            jobs.append(ex.submit(fetch_part, url, p, start, end, i))
        ok = all(j.result() for j in jobs)
    if not ok:
        print("存在未完成分段，可重跑续传")
        return 2

    tmp_out = out.with_suffix(out.suffix + ".assembling")
    with open(tmp_out, "wb") as fo:
        for p in parts:
            with open(p, "rb") as fi:
                while buf := fi.read(1 << 20):
                    fo.write(buf)
    if tmp_out.stat().st_size != total:
        print("大小不符")
        return 3
    tmp_out.replace(out)
    for p in parts:
        p.unlink(missing_ok=True)
    print(f"完成：{out} ({total} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())