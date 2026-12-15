#!/bin/bash
# 114_run_gen14.sh —— 14 个算例目录的跨断面泛化（把新增 4 条断面纳入五档表）
#
# 编号：0 r06gz  1 k1amp  2 damp  3 nw8  4 r05  5 jmnw3  6 r02  7 r01
#       8 r08    9 l13   10 r03  11 r07  12 l8   13 l9
#
# 口径与 108 一致：--hot tidal（身份通道=潮族，输入固定 7 通道）、--embargo 0.5、--val_frac 0.35
# 测试段为各算例 [4,8] d 的后 35%（约 6.6–8.0 d）。
#
# 两个必须写进结论的差别（相对 gen8 表）：
#   ① 留一这次训练 13 条（原来 9 条）→ 数据更多，数值天然偏好，不能与旧表逐行硬比；
#   ② 零样本沿用"只训 R06 族 3 条"的定义，与旧表可直接比。

set -u
cd "$(dirname "$0")/.." || exit 1
PY=~/anaconda3/envs/celt_env/bin/python
C="schism_2dv_r06gz:12.4206,schism_2dv_r06gz_k1amp:23.9345,schism_2dv_r06gz_damp:12.4206,schism_2dv_nw8:12.4206,schism_2dv_r05:12.4206,schism_2dv_jmnw3:12.4206,schism_2dv_r02:12.4206,schism_2dv_r01:12.4206,schism_2dv_r08:12.4206,schism_2dv_l13:12.4206,schism_2dv_r03:12.4206,schism_2dv_r07:12.4206,schism_2dv_l8:12.4206,schism_2dv_l9:12.4206"
LOG=results/gen14_pipeline.log
: > "$LOG"

run() { echo "[$(date +%H:%M:%S)] >>> $*" >>"$LOG"; "$@" >>"$LOG" 2>&1; echo "[$(date +%H:%M:%S)] <<< exit=$?" >>"$LOG"; }

# 1) 零样本：只训 R06 族（0,1,2），测新增 4 条
run $PY scripts/97_multi_case.py --tag zs14 --cases "$C" --train 0,1,2 --test 10,11,12,13 \
    --norm sample --val_frac 0.35 --embargo 0.5 --epochs 80 --hot tidal

# 2) 留一：训练其余 13 条，逐条测新增断面
for idx in 10 11 12 13; do
  tr=$(seq 0 13 | grep -v "^$idx$" | paste -sd, -)
  run $PY scripts/97_multi_case.py --tag "loo14_$idx" --cases "$C" --train "$tr" --test "$idx" \
      --norm sample --val_frac 0.35 --embargo 0.5 --epochs 80 --hot tidal
done

# 3) 微调：新 4 条各 51 帧，从零样本权重出发
for idx in 10 11 12 13; do
  run $PY scripts/97_multi_case.py --tag "fte14_$idx" --cases "$C" --train "$idx" --test "$idx" \
      --norm sample --val_frac 0.35 --embargo 0.5 --epochs 15 --lr 3e-4 --first_n 51 \
      --init results/model_zs_t.pt --hot tidal
done

# 4) 同分布：14 条联合训练
run $PY scripts/97_multi_case.py --tag all14 --cases "$C" --train 0,1,2,3,4,5,6,7,8,9,10,11,12,13 \
    --test 10,11,12,13 --norm sample --val_frac 0.35 --embargo 0.5 --epochs 80 --hot tidal

echo "[$(date +%H:%M:%S)] 全部完成" >>"$LOG"
