#!/bin/bash
# 通用分块并发下载器（Zenodo 单连接限速约 26KB/s，靠并发提速）
# 用法: ./dl_chunked.sh <url> <total_bytes> <out_file> [n_chunks]
set -u
URL="$1"
TOTAL="$2"
OUT="$3"
N="${4:-16}"

DIR="$(dirname "$OUT")/chunks_$(basename "$OUT" .zip)"
mkdir -p "$DIR"
CHUNK=$(( (TOTAL + N - 1) / N ))

fetch_one() {
  local i=$1
  local s=$(( i * CHUNK ))
  local e=$(( s + CHUNK - 1 ))
  [ $e -ge $TOTAL ] && e=$(( TOTAL - 1 ))
  local want=$(( e - s + 1 ))
  local f="$DIR/part_$(printf %02d $i)"
  local tries=0
  while [ $tries -lt 60 ]; do
    local have=0
    [ -f "$f" ] && have=$(stat -f%z "$f")
    [ "$have" -ge "$want" ] && return 0
    curl -s --max-time 300 -r "$(( s + have ))-$e" "$URL" >> "$f" 2>/dev/null
    tries=$((tries+1))
  done
  return 1
}

for i in $(seq 0 $((N-1))); do fetch_one $i & done
wait

cat "$DIR"/part_* > "$OUT"
SIZE=$(stat -f%z "$OUT")
echo "assembled=$SIZE expected=$TOTAL"
if [ "$SIZE" -eq "$TOTAL" ]; then
  unzip -tq "$OUT" > /dev/null 2>&1 && echo "ZIP_OK" || echo "ZIP_BAD"
else
  echo "SIZE_MISMATCH"
fi
