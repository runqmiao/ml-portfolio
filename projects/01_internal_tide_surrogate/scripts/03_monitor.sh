#!/bin/bash
# 监控 SCHISM 2DV 算例进度
# 用法：bash scripts/03_monitor.sh
D="/Users/miaorunqiao/mrq/mrqq/haixing/Linear_Internal_Wave_model/new/celt-residual-nn/schism_2dv"
LOG="$D/outputs/mirror.out"
TOTAL=432000      # rnday=15 d, dt=3 s

PID=$(pgrep -f pschism_OLDIO | head -1)
if [ -z "$PID" ]; then
  echo "状态：未在运行（可能已结束或崩溃，检查 $D/run.log）"
else
  echo "状态：运行中  PID=$PID"
fi

if [ -f "$LOG" ]; then
  STEP=$(grep "TIME STEP" "$LOG" | tail -1 | sed -E 's/.*TIME STEP= *([0-9]+).*/\1/')
  if [ -n "$STEP" ]; then
    PCT=$(awk -v a="$STEP" -v b="$TOTAL" 'BEGIN{printf "%.1f", a/b*100}')
    T=$(awk -v a="$STEP" 'BEGIN{printf "%.1f", a*3/3600}')
    echo "进度：$STEP / $TOTAL 步（$PCT%），模型时间 $T h"
    MT=$(stat -f %m "$LOG")
    NOW=$(date +%s)
    EL=$((NOW-MT))
    if [ "$EL" -lt 120 ]; then
      echo "日志更新：${EL} 秒前（正常在算）"
    else
      echo "日志更新：${EL} 秒前（⚠ 可能已卡住或系统休眠）"
    fi
    REST=$((TOTAL-STEP))
    RATE=$((STEP>0 ? STEP/$(stat -f %B "$LOG" >/dev/null 2>&1; echo 1) : 0))
  fi
  echo "输出帧：$(ls "$D"/outputs/schout_*.nc 2>/dev/null | wc -l | tr -d ' ') 个（每 1200 步一个 = 1 小时）"
fi

echo "内存/CPU：$(ps -o %cpu=,%mem= -p "$PID" 2>/dev/null || echo '（无权读取，以日志更新时间为准）')"
echo
echo "实时跟踪：tail -f $LOG"
