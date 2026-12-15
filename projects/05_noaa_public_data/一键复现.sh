#!/usr/bin/env bash
# 一键复现。分两段：数据（慢、可断点续传）+ 实验（快）。
# 用法：
#   bash 一键复现.sh data     # 只下数据
#   bash 一键复现.sh p1       # 只跑 P1（潮位补全 + 异常检测）
#   bash 一键复现.sh p2       # 只跑 P2（海温场重构）
#   bash 一键复现.sh all      # 全跑
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-$HOME/anaconda3/envs/celt_env/bin/python}
echo "使用解释器：$PY"
what=${1:-all}

run_p1 () {
  echo "== P1 数据体检 =="
  "$PY" p1_潮位补全/01_数据体检.py
  echo "== P1 基线 =="
  "$PY" p1_潮位补全/03_基线.py
  for m in multi single causal noharm; do
    echo "== P1 训练 $m =="
    "$PY" p1_潮位补全/04_训练.py --mode "$m" --epochs 40
  done
  echo "== P1 评估 =="
  "$PY" p1_潮位补全/05_评估.py
  echo "== P1 分层评估 =="
  "$PY" p1_潮位补全/08_分层评估.py
  echo "== P1 真实长洞 =="
  "$PY" p1_潮位补全/09_真实长洞.py
  echo "== P1 规模扫描（数据量 / 容量，约 8 分钟）=="
  "$PY" p1_潮位补全/13_规模扫描.py
  echo "== P1 滚动校准（α 稳不稳）=="
  "$PY" p1_潮位补全/14_滚动校准.py
  echo "== P1 余水位可解释度 + 气象消融 =="
  "$PY" p1_潮位补全/15_余水位可解释度.py
  "$PY" p1_潮位补全/16_气象消融.py
  echo "== P1 逐窗诊断 =="
  "$PY" p1_潮位补全/10_逐窗诊断.py
  echo "== P1 事件分层 + 5 种子集成区间（需先跑 04 的 5 个 seed）=="
  for s in 42 43 44 45 46; do
    [ -f "data/processed/p1_lstm_noharm_s${s}.pt" ] || "$PY" p1_潮位补全/04_训练.py --mode noharm --seed "$s" --epochs 40
  done
  "$PY" p1_潮位补全/11_不确定性与事件.py
  echo "== P1 分位数回归（区间）+ 长洞带重绘 =="
  "$PY" p1_潮位补全/12_分位数回归.py
  "$PY" p1_潮位补全/09_真实长洞.py
  echo "== P1 规模扫描（数据量 / 容量，约 8 分钟）=="
  "$PY" p1_潮位补全/13_规模扫描.py
  echo "== P1 滚动校准（α 稳不稳）=="
  "$PY" p1_潮位补全/14_滚动校准.py
  echo "== P1 余水位可解释度 + 气象消融 =="
  "$PY" p1_潮位补全/15_余水位可解释度.py
  "$PY" p1_潮位补全/16_气象消融.py
  echo "== P1 异常检测 =="
  "$PY" p1_潮位补全/06_异常检测.py
  echo "== P1 表格模型对照组（AutoGluon 同族，约 1 分钟）=="
  "$PY" p1_潮位补全/17_GBDT基线.py
  "$PY" p1_潮位补全/18_GBDT对照图.py
  echo "== P1 空间气象场筛选（需先下 NCEP R1，见 README 3.17）=="
  if [ -d data/raw/ncep ] && [ "$(ls -1 data/raw/ncep/*.nc 2>/dev/null | wc -l)" -ge 30 ]; then
    "$PY" p1_潮位补全/19_NCEP空间筛选.py
    "$PY" p1_潮位补全/20_NCEP筛选图.py
    # 下面三步要额外训练（noharm_sp / single_sp / single_nh），默认跳过，需要时置 SP_TRAIN=1
    # 3.19–3.20：外海信号与长上下文（需要多下 2 个岛站 + ONI，约 3 分钟）
    "$PY" p1_潮位补全/24_外海信号下载.py
    "$PY" p1_潮位补全/25_大尺度筛选.py
    "$PY" p1_潮位补全/28_大尺度基线.py
    "$PY" p1_潮位补全/29_长洞大尺度.py
    if [ "${BASIN_TRAIN:-0}" = "1" ]; then
      for m in noharm_basin single_basin; do "$PY" p1_潮位补全/04_训练.py --mode $m --epochs 40; done
      "$PY" p1_潮位补全/26_大尺度检验.py
    else
      echo "   跳过大尺度通道模型检验（设 BASIN_TRAIN=1 开启，需重训 2 个配置）"
    fi
    if [ "${L720_TRAIN:-0}" = "1" ]; then
      "$PY" p1_潮位补全/04_训练.py --mode noharm --L 720 --epochs 40
      "$PY" p1_潮位补全/27_长记忆.py
    else
      echo "   跳过 720h 长上下文（设 L720_TRAIN=1 开启，训练约 9 分钟）"
    fi
    # 推理入口（不训练，几十秒）：补 Pago_Bay 的真实长洞 + 一个可核对 168h 演示洞
    "$PY" p1_潮位补全/30_推理.py --station 1631428
    "$PY" p1_潮位补全/30_推理.py --station 1611400 --inject 168
    if [ "${SP_TRAIN:-0}" = "1" ]; then
      for m in noharm_sp single_sp single_nh; do "$PY" p1_潮位补全/04_训练.py --mode $m --epochs 40; done
      "$PY" p1_潮位补全/21_空间场消融.py
      "$PY" p1_潮位补全/22_空间场单站检验.py
      "$PY" p1_潮位补全/23_空间场结论图.py
    else
      echo "   跳过空间场消融（设 SP_TRAIN=1 开启，需重训 3 个配置）"
    fi
  else
    echo "   跳过：data/raw/ncep 不足 30 个文件"
  fi
  echo "== P1 导出 ONNX =="
  "$PY" p1_潮位补全/07_导出ONNX.py
}

run_p2 () {
  echo "== P2 看场 =="
  "$PY" p2_SST重构/01_看场.py
  echo "== P2 基线 =="
  "$PY" p2_SST重构/02_基线.py
  echo "== P2 训练 UNet =="
  "$PY" p2_SST重构/03_训练.py --epochs 60
  if [ "${P2_ABLATE:-0}" = "1" ]; then
    echo "== P2 消融（去 skip）=="
    "$PY" p2_SST重构/03_训练.py --epochs 60 --ablate-noskip
  fi
  if [ "${P2_IMPROVED:-1}" = "1" ]; then
    echo "== P2 改进版（双线性 + 梯度损失）=="
    "$PY" p2_SST重构/03_训练.py --epochs 60 --upsample bilinear --grad-weight 0.1
  fi
  echo "== P2 评估 =="
  "$PY" p2_SST重构/04_评估.py
}

case "$what" in
  data)
    "$PY" src/noaa_tide.py tide
    "$PY" src/noaa_tide.py met
    "$PY" src/oisst.py download
    "$PY" src/oisst.py build
    ;;
  p1) run_p1 ;;
  p2) run_p2 ;;
  all)
    "$PY" src/noaa_tide.py tide
    "$PY" src/noaa_tide.py met
    "$PY" src/oisst.py download
    "$PY" src/oisst.py build
    run_p1
    run_p2
    ;;
  *) echo "未知参数：$what（可选 data / p1 / p2 / all）"; exit 1 ;;
esac

echo "完成。图在 figures/，指标在 data/processed/*.csv"