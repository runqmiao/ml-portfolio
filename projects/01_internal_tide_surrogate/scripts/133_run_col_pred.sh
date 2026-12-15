#!/usr/bin/env bash
# 预注册预测检验：r05/r02/l13 的 col192（seed0，与 7 留一同划分）
set -u
cd "/Users/miaorunqiao/mrq/mrqq/haixing/Linear_Internal_Wave_model/new/celt-residual-nn"
PY=~/anaconda3/envs/celt_env/bin/python
C="schism_2dv_r06gz:12.4206,schism_2dv_r06gz_k1amp:23.9345,schism_2dv_r06gz_damp:12.4206,schism_2dv_nw8:12.4206,schism_2dv_r05:12.4206,schism_2dv_jmnw3:12.4206,schism_2dv_r02:12.4206,schism_2dv_r01:12.4206,schism_2dv_r08:12.4206,schism_2dv_l13:12.4206"
for idx in 4 6 9; do tr=$(seq 0 9 | grep -v "^$idx$" | paste -sd, -)
  tag="predcol_t_$idx"; od="results/predcol"
  mkdir -p "$od"
  [ -f "$od/metrics_${tag}.json" ] && { echo "skip $tag"; continue; }
  $PY scripts/97_multi_case.py --tag "$tag" --cases "$C" --train "$tr" --test "$idx" \
    --norm sample --val_frac 0.35 --embargo 0.5 --epochs 80 --batch 8 --hot tidal --seed 0 \
    --arch col --col_width 192 --outdir "$od" 2>&1 | grep -E "^\[|\^"
done
echo DONE
