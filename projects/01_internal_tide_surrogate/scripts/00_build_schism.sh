#!/bin/bash
# 编译 SCHISM（macOS arm64，OpenMP 单机版）
# 用法：bash scripts/00_build_schism.sh
set -e

SCHISM_SRC="${SCHISM_SRC:-$HOME/mrq/mrqq/SCHISM/schism-master}"
BUILD_DIR="$SCHISM_SRC/build"

source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate schism

echo "== 工具链 =="
gfortran --version | head -1
cmake --version | head -1
nf-config --version 2>/dev/null || echo "nf-config 缺失"

if [ ! -d "$SCHISM_SRC" ]; then
  echo "找不到源码目录：$SCHISM_SRC"; exit 1
fi

mkdir -p "$BUILD_DIR"
cd "$SCHISM_SRC"

echo "== configure =="
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_MPI=OFF \
  -DNetCDF_DIR="$CONDA_PREFIX" 2>&1 | tail -20

echo "== build =="
cmake --build build -j8 2>&1 | tail -25

echo "== 结果 =="
if [ -x "$BUILD_DIR/bin/pschism" ]; then
  file "$BUILD_DIR/bin/pschism"
  echo "编译成功：$BUILD_DIR/bin/pschism"
else
  echo "未找到 pschism，请检查上面的报错"
  find "$BUILD_DIR" -maxdepth 3 -name "pschism*" 2>/dev/null
fi
