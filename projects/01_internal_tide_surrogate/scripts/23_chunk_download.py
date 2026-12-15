#!/usr/bin/env python3
"""多线程分块下载（应对单连接限速）。用法: 23_chunk_download.py <url> <outfile> [threads] [chunkMB]"""
import sys, os, time, threading, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Safari/605.1.15"
url, out = sys.argv[1], sys.argv[2]
NTH = int(sys.argv[3]) if len(sys.argv) > 3 else 12
CH = (int(sys.argv[4]) if len(sys.argv) > 4 else 8) * 1024 * 1024
# 先取总长度
h = subprocess.run(["curl","-sS","-A",UA,"-I","-L",url], capture_output=True, text=True)
length = None
for line in h.stdout.splitlines():
    if line.lower().startswith("content-length:"):
        length = int(line.split(":")[1])
if not length:
    sys.exit("无法取得文件长度")
n = (length + CH - 1) // CH
tmp = out + ".parts"; os.makedirs(tmp, exist_ok=True)
done = {}
lock = threading.Lock()
def grab(i):
    p = f"{tmp}/{i:05d}"
    if os.path.exists(p) and os.path.getsize(p) == min(CH, length - i*CH):
        with lock: done[i] = 1
        return
    s, e = i*CH, min(length-1, (i+1)*CH-1)
    for attempt in range(5):
        r = subprocess.run(["curl","-sS","-A",UA,"--max-time","600","-r",f"{s}-{e}","-o",p,url],
                           capture_output=True)
        if os.path.exists(p) and os.path.getsize(p) == e-s+1:
            with lock: done[i] = 1
            return
        time.sleep(3)
with ThreadPoolExecutor(max_workers=NTH) as ex:
    futs = [ex.submit(grab, i) for i in range(n)]
    last = 0
    while any(not f.done() for f in futs):
        time.sleep(15)
        with lock: k = len(done)
        mb = sum(os.path.getsize(f"{tmp}/{i:05d}") for i in range(n) if os.path.exists(f"{tmp}/{i:05d}"))/1e6
        print(f"[{time.strftime('%H:%M:%S')}] {k}/{n} chunks, {mb:.0f}/{length/1e6:.0f} MB", flush=True)
with open(out, "wb") as f:
    for i in range(n):
        with open(f"{tmp}/{i:05d}", "rb") as g: f.write(g.read())
print("DONE", out, os.path.getsize(out)/1e6, "MB")
