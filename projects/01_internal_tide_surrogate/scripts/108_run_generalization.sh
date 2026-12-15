#!/bin/bash
# 108_run_generalization.sh —— 10 个算例目录的跨断面泛化流水线（潮族身份通道版）。
#
# 编号：0 r06gz(M2) 1 r06gz_k1amp(K1) 2 r06gz_damp 3 nw8 4 r05 5 jmnw3 6 r02 7 r01 8 r08 9 l13
#
# 为什么用 --hot tidal：
#   历史口径的 one-hot 编码的是"算例身份"，维度随算例数变化（3 算例=8 通道，10 算例=15 通道），
#   ① 不同算例数的实验不可比；② 部署到新断面时根本没有合法的 ID 可喂。
#   改成只给潮族（M2/K1）后，输入通道固定 7，且新断面天然可给。
#
# 统一口径：--embargo 0.5 --val_frac 0.35 → 测试段为各算例 [4,8] d 的后 35%（约 6.6–8.0 d，29 帧）

set -u
cd "$(dirname "$0")/.." || exit 1
PY=~/anaconda3/envs/celt_env/bin/python
C="schism_2dv_r06gz:12.4206,schism_2dv_r06gz_k1amp:23.9345,schism_2dv_r06gz_damp:12.4206,schism_2dv_nw8:12.4206,schism_2dv_r05:12.4206,schism_2dv_jmnw3:12.4206,schism_2dv_r02:12.4206,schism_2dv_r01:12.4206,schism_2dv_r08:12.4206,schism_2dv_l13:12.4206"
LOG=results/gen_pipeline.log
: > "$LOG"

run() { echo "[$(date +%H:%M:%S)] >>> $*" >>"$LOG"; "$@" >>"$LOG" 2>&1; echo "[$(date +%H:%M:%S)] <<< exit=$?" >>"$LOG"; }

# 1) 同分布：10 条联合训练
run $PY scripts/97_multi_case.py --tag all_t --cases "$C" --train 0,1,2,3,4,5,6,7,8,9 \
    --test 3,4,5,6,7,8,9 --norm sample --val_frac 0.35 --embargo 0.5 --epochs 80 --hot tidal

# 2) 留一：训练其余 9 条
for idx in 3 4 5 6 7 8 9; do
  tr=$(seq 0 9 | grep -v "^$idx$" | paste -sd, -)
  run $PY scripts/97_multi_case.py --tag "loo_t_$idx" --cases "$C" --train "$tr" --test "$idx" \
      --norm sample --val_frac 0.35 --embargo 0.5 --epochs 80 --hot tidal
done

# 3) 微调：新 4 条各 51 帧，从零样本权重出发
for idx in 6 7 8 9; do
  run $PY scripts/97_multi_case.py --tag "fte_t_$idx" --cases "$C" --train "$idx" --test "$idx" \
      --norm sample --val_frac 0.35 --embargo 0.5 --epochs 15 --lr 3e-4 --first_n 51 \
      --init results/model_zs_t.pt --hot tidal
done

echo "[$(date +%H:%M:%S)] 全部完成" >>"$LOG"
