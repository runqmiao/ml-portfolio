#!/usr/bin/env bash
# 均值一致性损失：seed=1 复核（只跑 λ=0 与 λ=1.0 两臂，3 断面）
set -u
cd "/Users/miaorunqiao/mrq/mrqq/haixing/Linear_Internal_Wave_model/new/celt-residual-nn"
PY=~/anaconda3/envs/celt_env/bin/python
C="schism_2dv_r06gz:12.4206,schism_2dv_r06gz_k1amp:23.9345,schism_2dv_r06gz_damp:12.4206,schism_2dv_nw8:12.4206,schism_2dv_r05:12.4206,schism_2dv_jmnw3:12.4206,schism_2dv_r02:12.4206,schism_2dv_r01:12.4206,schism_2dv_r08:12.4206,schism_2dv_l13:12.4206"
for arm in "s1m0 0.0" "s1m10 1.0"; do
  set -- $arm; tag=$1; lam=$2; od="results/meanloss_$tag"
  for idx in 3 5 7; do tr=$(seq 0 9 | grep -v "^$idx$" | paste -sd, -)
    [ -f "$od/metrics_${tag}_t_${idx}.json" ] && { echo "skip $tag $idx"; continue; }
    $PY scripts/97_multi_case.py --tag "${tag}_t_${idx}" --cases "$C" --train "$tr" --test "$idx" \
      --norm sample --val_frac 0.35 --embargo 0.5 --epochs 80 --batch 4 --hot tidal --seed 1 \
      --seq 21 --mean_w "$lam" --outdir "$od" 2>&1 | grep -E "^\["
  done
done
echo DONE
