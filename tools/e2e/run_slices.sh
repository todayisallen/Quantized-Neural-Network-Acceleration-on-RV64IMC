#!/bin/bash
# run_slices.sh - 把切好的段平行丟給 VCS 跑，可中斷、可續跑、可多台機器同時跑同一個資料夾
#
#   bash run_slices.sh 切段資料夾 WALLY資料夾 -j 平行數 [-t 暫存資料夾]
#   例: nohup bash run_slices.sh ~/ca-project/e2e/X2 ~/ca-project/cvw -j 8 > X2.log 2>&1 &
#
# 先執行過 source ~/ca-project/wally-env.sh。結果在 切段資料夾/results/<編號>.txt，log 在 logs/。
HERE=$(cd "$(dirname "$0")" && pwd)
CKPT=$HERE/ckpt
SIM=${SIM:-vcs}

one() {                                   # 跑一段；由 xargs 呼叫
  local i=$1 res=$DIR/results/$1.txt lock=$DIR/results/$1.lock w=$TMPB/$NAME.$1 log=$DIR/logs/$1.log
  [ -s "$res" ] && return 0
  mkdir "$lock" 2>/dev/null || return 0   # 別台機器正在跑
  echo "$HOSTNAME $$" > "$lock/owner"
  mkdir -p "$w"
  if "$CKPT" elf "$DIR" "$i" "$w/s$i.elf" > "$log" 2>&1; then
    wsim rv64gc "$w/s$i.elf" --sim "$SIM" --name "${NAME}_s$i" --args "+vcs+lic+wait" >> "$log" 2>&1
  fi
  if grep -q "^SLICE i=$i .* e=0 *\$" "$log"; then
    grep "^SLICE i=$i " "$log" | head -1 > "$res.tmp" && mv "$res.tmp" "$res"
    echo "$(date '+%m/%d %H:%M') 完成 $i  $(cat "$res")"
  else
    echo "$(date '+%m/%d %H:%M') 失敗 $i  看 $log：$(grep "^SLICE" "$log" | head -1)"
  fi
  rm -rf "$w" "$lock"
}
if [ "$1" = --one ]; then one "$2"; exit 0; fi

usage() { sed -n '2,8p' "$0"; exit 2; }
[ $# -ge 2 ] || usage
export DIR=$(cd "$1" 2>/dev/null && pwd) WALLY=$(cd "$2" 2>/dev/null && pwd); shift 2
[ -f "$DIR/slices.tsv" ] || { echo "找不到切段資料，先執行 ckpt split"; exit 1; }
[ -x "$WALLY/bin/wsim" ] || { echo "WALLY 資料夾不對 (找不到 bin/wsim)"; exit 1; }
[ -x "$CKPT" ] || { echo "先編譯: gcc -std=gnu99 -O2 -o ckpt ckpt.c"; exit 1; }
J=1; TMPB=$DIR/run
while [ $# -gt 0 ]; do
  case $1 in -j) J=$2; shift 2;; -t) TMPB=$2; shift 2;; *) usage;; esac
done
export PATH=$WALLY/bin:$PATH NAME=$(basename "$DIR") TMPB SIM
mkdir -p "$DIR/results" "$DIR/logs" "$TMPB"
# 清掉這台機器上已經不在的行程留下的鎖 (上次被中斷)
for l in "$DIR"/results/*.lock; do
  [ -d "$l" ] || continue
  read -r h p < "$l/owner" 2>/dev/null
  if [ "$h" = "$HOSTNAME" ] && ! kill -0 "$p" 2>/dev/null; then rm -rf "$l"; fi
done
todo() {                                  # 還沒有結果的段，長的在前
  grep -v '^#' "$DIR/slices.tsv" | sort -t"$(printf '\t')" -k6,6nr | while IFS=$'\t' read -r i _; do
    [ -s "$DIR/results/$i.txt" ] || echo "$i"
  done
}
N=$(todo | wc -l)
echo "WALLY=$WALLY  段數 $(grep -vc '^#' "$DIR/slices.tsv")，還沒跑 $N，平行 $J"
[ "$N" -eq 0 ] && exit 0
# 先單獨跑最短的一段：順便完成 VCS 編譯，也確認環境正常
S=$(todo | tail -1); one "$S"
[ -s "$DIR/results/$S.txt" ] || { [ -d "$DIR/results/$S.lock" ] || { echo "第一段就失敗，先停。"; exit 1; }; }
todo | xargs -P "$J" -I{} bash "$HERE/$(basename "$0")" --one {}
echo "這台機器結束，還沒完成的段：$(todo | wc -l)"
