set -eu
source paper_coev/smac_p13/env.sh
NLANES="${2:-6}"
ids=()
for ((i=0; i<NLANES; i++)); do
  CUDA_VISIBLE_DEVICES=$((i%4)) "$Q" -Bu "$S/$1.py" "$i" "$NLANES" > "$Z/logs/$1.$i.log" 2>&1 &
  ids+=($!)
  sleep 0.4
done
r=0
for i in "${ids[@]}"; do wait "$i" || r=1; done
echo "$r" > "$Z/logs/$1.exit"
exit "$r"
