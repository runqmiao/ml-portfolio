#!/bin/bash
# F3 inlines.zip 16路分块并发下载（Zenodo 单连接限速约 26KB/s）
set -u
URL="https://zenodo.org/api/records/1471548/files/inlines.zip/content"
TOTAL=637187326
N=16
DIR="$HOME/mrq/mrqq/机器学习/地震相分割/data/raw/dl/chunks"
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
  while [ $tries -lt 40 ]; do
    local have=0
    [ -f "$f" ] && have=$(stat -f%z "$f")
    if [ "$have" -ge "$want" ]; then return 0; fi
    curl -s --max-time 300 -r "$(( s + have ))-$e" "$URL" >> "$f" 2>/dev/null
    tries=$((tries+1))
  done
  return 1
}

for i in $(seq 0 $((N-1))); do
  fetch_one $i &
done
wait

# 校验并拼接
rm -f "$DIR/../inlines.zip"
cat "$DIR"/part_* > "$DIR/../inlines.zip"
SIZE=$(stat -f%z "$DIR/../inlines.zip")
echo "assembled=$SIZE expected=$TOTAL"
if [ "$SIZE" -eq "$TOTAL" ]; then
  unzip -tq "$DIR/../inlines.zip" > /dev/null 2>&1 && echo "ZIP_OK" || echo "ZIP_BAD"
else
  echo "SIZE_MISMATCH"
fi
