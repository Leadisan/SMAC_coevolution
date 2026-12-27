set -eu
source paper_coev/smac_p6/env.sh
ids=()
for g in 0 1 2 3; do
 CUDA_VISIBLE_DEVICES=$g "$Q" -Bu "$S/$1.py" "$g" >"$Z/logs/$1.$g.log" 2>&1 &
 ids+=($!)
done
r=0
for i in "${ids[@]}";do wait "$i" || r=1;done
echo "$r" >"$Z/logs/$1.exit"
exit "$r"
