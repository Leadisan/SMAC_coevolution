set -eu
source paper_coev/smac_p8/env.sh
ids=()
for i in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$((i%4)) "$Q" -Bu "$S/$1.py" "$i" > "$Z/logs/$1.$i.log" 2>&1 &
  ids+=($!)
  sleep 0.5
done
r=0
for i in "${ids[@]}"; do wait "$i" || r=1; done
echo "$r" > "$Z/logs/$1.exit"
exit "$r"
