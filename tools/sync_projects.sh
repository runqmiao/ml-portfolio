#!/usr/bin/env bash
# 把八个原始项目目录同步进本仓库的 projects/
#
# 用法：
#   bash tools/sync_projects.sh          # 全量同步
#   bash tools/sync_projects.sh 02 03    # 只同步指定编号
#
# 规则：
#   01 内潮代理：只导出 git 已跟踪的文件（数据/中间数组本来就没进库）
#   02–05：按排除规则拷工作树（数据、权重、缓存不进库）
#   06–07：只同步脚本、文档和 notebook（结果数组与图件按快照管理）
#   08：三个子项目同步代码、文档和图；结果摘要保留仓库内快照
#   同步后用 git status 看差异，确认无误再 commit。

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

SRC01="$HOME/mrq/mrqq/haixing/Linear_Internal_Wave_model/new/celt-residual-nn"
SRC02="$HOME/mrq/mrqq/硕士1/硕士1/LSTM补全_从0开始"
SRC03="$HOME/mrq/mrqq/机器学习/地震相分割"
SRC04="$HOME/mrq/mrqq/机器学习/BMS方向补齐"
SRC05="$HOME/mrq/mrqq/机器学习/公开数据ML_2026-12"
SRC06="$HOME/mrq/mrqq/haixing/Linear_Internal_Wave_model/new/pinn-kdv-isw"
SRC07="$HOME/mrq/mrqq/haixing/Linear_Internal_Wave_model/new/pinn-freq-tide"
SRC08="$HOME/mrq/mrqq/机器学习/海洋视觉感知_2026-12"

COMMON_EXCLUDES=(
  --exclude '.git'
  --exclude '__pycache__/'
  --exclude '.ipynb_checkpoints/'
  --exclude '.DS_Store'
  --exclude '*.pt'
  --exclude '*.pth'
)

sync_01() {
  rm -rf "$REPO/projects/01_internal_tide_surrogate"
  mkdir -p "$REPO/projects/01_internal_tide_surrogate"
  git -C "$SRC01" archive HEAD | tar -x -C "$REPO/projects/01_internal_tide_surrogate" \
    --exclude='data/*' --exclude='synthetic/*' --exclude='results/*.npz'
}

sync_02() {
  rsync -a --delete "${COMMON_EXCLUDES[@]}" --exclude '数据/' \
    --exclude 'notebooks/' --exclude 'external_covariates/' \
    "$SRC02/" "$REPO/projects/02_tide_gap_filling/"
}

sync_03() {
  rsync -a --delete "${COMMON_EXCLUDES[@]}" --exclude 'data/' \
    "$SRC03/" "$REPO/projects/03_f3_facies_segmentation/"
}

sync_04() {
  rsync -a --delete "${COMMON_EXCLUDES[@]}" --exclude '_飞书附录二.xml' \
    "$SRC04/" "$REPO/projects/04_bms_anomaly_detection/"
}

sync_05() {
  rsync -a --delete "${COMMON_EXCLUDES[@]}" \
    --exclude 'data/raw/' --exclude 'data/processed/*.pkl' \
    --exclude 'data/processed/*.npz' --exclude 'data/processed/*.pt' \
    "$SRC05/" "$REPO/projects/05_noaa_public_data/"
}

sync_06() {
  rsync -a --delete "${COMMON_EXCLUDES[@]}" --exclude 'results/' --exclude '*.npz' --exclude '*.npy' \
    "$SRC06/" "$REPO/projects/06_pinn_kdv_isw/"
}

sync_07() {
  rsync -a --delete "${COMMON_EXCLUDES[@]}" --exclude 'results/' --exclude '*.npz' --exclude '*.npy' \
    "$SRC07/" "$REPO/projects/07_pinn_freq_tide/"
}

sync_08() {
  for sub in sar_ship_detection sar_internal_wave maritime_video_mot; do
    rsync -a --delete "${COMMON_EXCLUDES[@]}" \
      --exclude 'data/' --exclude 'weights/' --exclude 'results/' \
      --exclude 'models/' --exclude 'deploy/results/' --exclude '*.onnx' \
      "$SRC08/$sub/" "$REPO/projects/08_marine_vision/$sub/"
  done
}

targets=("$@")
if [ ${#targets[@]} -eq 0 ]; then targets=(01 02 03 04 05 06 07 08); fi

for n in "${targets[@]}"; do
  case "$n" in
    01) sync_01; echo "已同步 01 内潮代理" ;;
    02) sync_02; echo "已同步 02 潮位补全" ;;
    03) sync_03; echo "已同步 03 F3 分割" ;;
    04) sync_04; echo "已同步 04 BMS" ;;
    05) sync_05; echo "已同步 05 公开数据" ;;
    06) sync_06; echo "已同步 06 PINN KdV" ;;
    07) sync_07; echo "已同步 07 频域内潮 PINN" ;;
    08) sync_08; echo "已同步 08 海洋视觉感知" ;;
    *) echo "未知编号：$n" >&2; exit 1 ;;
  esac
done

echo
echo "下一步：git -C \"$REPO\" status --short"