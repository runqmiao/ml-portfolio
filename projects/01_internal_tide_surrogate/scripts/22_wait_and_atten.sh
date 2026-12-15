#!/bin/bash
# 等 pschism 退出后自动跑衰减分析（22_attenuation_tja1.py）
cd "$(dirname "$0")/.." || exit 1
LOG=schism_2dv/atten_watch.log
echo "[$(date '+%F %T')] watcher start" > "$LOG"
while ps -axo comm | grep -q pschism; do sleep 300; done
echo "[$(date '+%F %T')] pschism exited -> run 22" >> "$LOG"
~/anaconda3/envs/pyschism/bin/python scripts/22_attenuation_tja1.py >> "$LOG" 2>&1
echo "[$(date '+%F %T')] done rc=$?" >> "$LOG"
