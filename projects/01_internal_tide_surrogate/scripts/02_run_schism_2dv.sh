#!/bin/bash
# 运行 SCHISM 2DV 内潮算例（macOS 单机，OLDIO 版）
# 用法：bash scripts/02_run_schism_2dv.sh
D="/Users/miaorunqiao/mrq/mrqq/haixing/Linear_Internal_Wave_model/new/celt-residual-nn/schism_2dv"
BIN="/Users/miaorunqiao/mrq/mrqq/SCHISM/schism-master/build_oldio/bin/pschism_OLDIO_TVD-VL"

cd "$D" || exit 1
export PATH="/Users/miaorunqiao/anaconda3/envs/schism/bin:$PATH"
mkdir -p outputs

if pgrep -f pschism_OLDIO > /dev/null; then
  echo "已有算例在跑，先停止再运行"; exit 1
fi

nohup "$BIN" 0 > run.log 2>&1 < /dev/null &
PID=$!
echo "已启动 PID=$PID，日志：$D/run.log"
echo "查看进度：tail -f $D/run.log"
echo "输出目录：$D/outputs"
