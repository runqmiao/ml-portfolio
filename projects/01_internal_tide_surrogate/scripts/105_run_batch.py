# -*- coding: utf-8 -*-
"""105_run_batch.py —— 批量跑多个 2DV 算例（可断点续跑）。

为什么要这个脚本：
  后台长任务在会话间隙会被回收（历史上 FNO 训练 ep20、阻尼算例 149 帧、NW8 161 帧都被掐过）。
  所以把"跑哪几个算例、几路并发、每路几线程、跑到第几帧"全部落到脚本里，
  被回收后重跑同一条命令即可从"还没跑完的算例"接着来，已完成的自动跳过。

并发策略（实测依据）：
  单个 251 单元 2DV 算例的 OpenMP 扩展性很差：1 个 6 线程个体最快（1.5 帧/分钟），
  但同时跑 3 个时单例降到约 1 帧/分钟、总吞吐反而更高。
  这里取 2 路并发 × 4 线程（11 逻辑核里留 3 核给日常使用，不把机器跑满）。

进度判据：outputs/schout_*.nc 的个数；160 帧 = 8 天（1.2 h 一帧）。

用法：
  python scripts/105_run_batch.py schism_2dv_r02 schism_2dv_r01 schism_2dv_r08 schism_2dv_l13
"""
import os
import subprocess
import sys
import time

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = "/Users/miaorunqiao/mrq/mrqq/SCHISM/schism-master/build_oldio_omp/bin/pschism_OLDIO_TVD-VL"
NFULL = 160          # 8 天满帧数
CONC = 2             # 并发路数
THREADS = 4          # 每路线程数
LOGDIR = os.path.join(PROJ, "results")


def nframes(case):
    d = os.path.join(PROJ, case, "outputs")
    if not os.path.isdir(d):
        return 0
    return len([f for f in os.listdir(d) if f.startswith("schout_") and f.endswith(".nc")])


def launch(case, tag):
    log = open(os.path.join(LOGDIR, "batch_%s.log" % case), "w")
    env = dict(os.environ, OMP_NUM_THREADS=str(THREADS))
    p = subprocess.Popen([BIN], cwd=os.path.join(PROJ, case), stdout=log, stderr=subprocess.STDOUT, env=env)
    print("[%s] 启动 %s (pid %d, %d 线程)" % (time.strftime("%H:%M:%S"), case, p.pid, THREADS), flush=True)
    return p, log


def main():
    cases = sys.argv[1:]
    pending = [c for c in cases if nframes(c) < NFULL]
    for c in cases:
        print("%-22s 已有 %3d/%d 帧%s" % (c, nframes(c), NFULL, "" if c in pending else "  → 跳过"), flush=True)
    if not pending:
        print("全部已完成"); return

    running = {}
    while pending or running:
        while pending and len(running) < CONC:
            c = pending.pop(0)
            running[c] = launch(c, None)
        time.sleep(60)
        for c in list(running):
            p, log = running[c]
            if p.poll() is not None:
                log.close()
                print("[%s] %s 结束（退出码 %s），%d 帧" % (time.strftime("%H:%M:%S"), c, p.returncode, nframes(c)), flush=True)
                running.pop(c)
        print("[%s] 进度 %s" % (time.strftime("%H:%M:%S"),
              "  ".join("%s=%d" % (c, nframes(c)) for c in list(running) or ["—"])), flush=True)


if __name__ == "__main__":
    main()
