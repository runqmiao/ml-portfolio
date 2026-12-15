#!/bin/bash
# 122_run_gen_weighted.sh —— 与 108 完全同口径，但训练损失改为体积加权（--wloss dz）。
# 输出全部落在 results/wloss/，不覆盖 108 产出的历史权重，便于 A/B 对比。
set -u
cd "$(dirname "$0")/.." || exit 1
PY=~/anaconda3/envs/celt_env/bin/python
C="schism_2dv_r06gz:12.4206,schism_2dv_r06gz_k1amp:23.9345,schism_2dv_r06gz_damp:12.4206,schism_2dv_nw8:12.4206,schism_2dv_r05:12.4206,schism_2dv_jmnw3:12.4206,schism_2dv_r02:12.4206,schism_2dv_r01:12.4206,schism_2dv_r08:12.4206,schism_2dv_l13:12.4206"
OUT=results/wloss
LOG=$OUT/pipeline.log
mkdir -p "$OUT"; : > "$LOG"

run() { echo "[$(date +%H:%M:%S)] >>> $*" >>"$LOG"; "$@" >>"$LOG" 2>&1; echo "[$(date +%H:%M:%S)] <<< exit=$?" >>"$LOG"; }

# 0) 零样本：只在 R06 族（0,1,2）上训练，测试其余 7 条
run $PY scripts/97_multi_case.py --tag zs_t --cases "$C" --train 0,1,2 --test 3,4,5,6,7,8,9 \
    --norm sample --val_frac 0.35 --embargo 0.5 --epochs 80 --hot tidal --wloss dz --outdir "$OUT"

# 1) 同分布：10 条联合训练
run $PY scripts/97_multi_case.py --tag all_t --cases "$C" --train 0,1,2,3,4,5,6,7,8,9 \
    --test 3,4,5,6,7,8,9 --norm sample --val_frac 0.35 --embargo 0.5 --epochs 80 --hot tidal \
    --wloss dz --outdir "$OUT"

# 2) 留一：训练其余 9 条
for idx in 3 4 5 6 7 8 9; do
  tr=$(seq 0 9 | grep -v "^$idx$" | paste -sd, -)
  run $PY scripts/97_multi_case.py --tag "loo_t_$idx" --cases "$C" --train "$tr" --test "$idx" \
      --norm sample --val_frac 0.35 --embargo 0.5 --epochs 80 --hot tidal --wloss dz --outdir "$OUT"
done

# 3) 微调：新 4 条各 51 帧，从零样本权重出发
for idx in 6 7 8 9; do
  run $PY scripts/97_multi_case.py --tag "fte_t_$idx" --cases "$C" --train "$idx" --test "$idx" \
      --norm sample --val_frac 0.35 --embargo 0.5 --epochs 15 --lr 3e-4 --first_n 51 \
      --init "$OUT/model_zs_t.pt" --hot tidal --wloss dz --outdir "$OUT"
done

echo "[$(date +%H:%M:%S)] 全部完成" >>"$LOG"
