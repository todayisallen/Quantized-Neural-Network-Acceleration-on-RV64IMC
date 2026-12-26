#!/bin/bash
# sum_slices.sh - 看進度、加總整個模型的 cycle
#   bash sum_slices.sh 切段資料夾                    一個版本
#   bash sum_slices.sh 基準資料夾 改良資料夾          兩個版本都跑完時，多印加速比
total() {   # 印出 "完成 cycle instret" 供比較
  awk -F'\t' -v d="$1" '!/^#/{f=d "/results/" $1 ".txt"; if((getline l < f)>0){split(l,a," "); for(k in a){split(a[k],b,"="); v[b[1]]=b[2]} c+=v["c"]; n+=v["n"]} else m++; close(f)} END{printf "%d %.0f %.0f\n", m, c, n}' "$1/slices.tsv"
}
show() {
  [ -f "$1/slices.tsv" ] || { echo "$1 沒有 slices.tsv"; exit 1; }
  echo "=== $1"
  awk -F'\t' -v d="$1" -v span="$(awk '/^invoke_span/{print $2}' "$1/info.txt")" '
    !/^#/ { S++; T+=$6; f=d "/results/" $1 ".txt"; o=$2; tag[o]=$3; if(o>mx)mx=o
      if ((getline l < f) > 0) { split(l,a," "); for(k in a){split(a[k],b,"="); v[b[1]]=b[2]}
        if (v["i"]!=$1 || v["e"]!=0 || v["n"]!=$6) { printf "段 %s 的結果不對: %s\n",$1,l; bad++ }
        D++; Tn+=$6; c[o]+=v["c"]; n[o]+=v["n"]; C+=v["c"]; Nn+=v["n"] } else miss[o]++
      close(f) }
    END {
      printf "完成 %d / %d 段 (指令數的 %.1f%%)\n", D, S, 100*Tn/T
      if (bad) { print "有段落的檢查沒過，不加總"; exit }
      if (D<S) { print "還沒跑完，不印總數"; exit }
      printf "\n%4s  %-20s %16s %16s %6s %7s\n","層","operator","cycle","instret","CPI","占比"
      for(o=0;o<=mx;o++) printf "%4d  %-20s %16.0f %16.0f %6.3f %6.1f%%\n",o,tag[o],c[o],n[o],c[o]/n[o],100*c[o]/C
      printf "\nInvoke 合計 cycle    %16.0f\nInvoke 合計 instret  %16.0f  (完整程式 %.0f，差 %d 條 = 切點)\nCPI                  %16.4f\n",C,Nn,span,span-Nn,C/Nn
      printf "所有 %d 段結束時的暫存器、記憶體、指令數都與完整程式一致 (e=0)\n",S }' "$1/slices.tsv"
}
[ $# -ge 1 ] || { sed -n '2,5p' "$0"; exit 2; }
show "$1"
if [ -n "$2" ]; then
  echo; show "$2"; read -r m1 c1 n1 <<< "$(total "$1")"; read -r m2 c2 n2 <<< "$(total "$2")"
  if [ "$m1" = 0 ] && [ "$m2" = 0 ]; then
    awk -v a="$c1" -v b="$c2" -v x="$n1" -v y="$n2" 'BEGIN{printf "\n=== %s / %s\ncycle 加速比    %.3fx\n指令數減少比  %.3fx\n","'"$(basename "$1")"'","'"$(basename "$2")"'",a/b,x/y}'
  fi
fi
