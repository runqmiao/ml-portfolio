#!/bin/bash
# 124_run_gen_tctx.sh —— 给网络喂过去 2 帧粗场（时间上下文），检验 M4/高频相位是否改善。
# 与 108 同超参，唯一差别是 --tctx 2；输出落在 results/tctx/。
set -u
cd "$(dirname "$0")/.." || exit 1
PY=~/anaconda3/envs/celt_env/bin/python
C="schism_2dv_r06gz:12.4206,schism_2dv_r06gz_k1amp:23.9345,schism_2dv_r06gz_damp:12.4206,schism_2dv_nw8:12.4206,schism_2dv_r05:12.4206,schism_2dv_jmnw3:12.4206,schism_2dv_r02:12.4206,schism_2dv_r01:12.4206,schism_2dv_r08:12.4206,schism_2dv_l13:12.4206"
OUT=results/tctx
LOG=$OUT/pipeline.log
mkdir -p "$OUT"; : > "$LOG"
run() { echo "[$(date +%H:%M:%S)] >>> $*" >>"$LOG"; "$@" >>"$LOG" 2>&1; echo "[$(date +%H:%M:%S)] <<< exit=$?" >>"$LOG"; }

run $PY scripts/97_multi_case.py --tag all_t --cases "$C" --train 0,1,2,3,4,5,6,7,8,9 \
    --test 3,4,5,6,7,8,9 --norm sample --val_frac 0.35 --embargo 0.5 --epochs 80 --hot tidal \
    --tctx 2 --outdir "$OUT"
for idx in 3 4 5 6 7 8 9; do
  tr=$(seq 0 9 | grep -v "^$idx$" | paste -sd, -)
  run $PY scripts/97_multi_case.py --tag "loo_t_$idx" --cases "$C" --train "$tr" --test "$idx" \
      --norm sample --val_frac 0.35 --embargo 0.5 --epochs 80 --hot tidal \
      --tctx 2 --outdir "$OUT"
done
echo "[$(date +%H:%M:%S)] 全部完成" >>"$LOG"
