set -euo pipefail
source paper_coev/craft_p3/env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false
await_phase(){
 local tag="$1" i
 for i in {1..1350}; do
  if [[ -f "$W/logs/$tag.3.log" ]] && [[ $(grep -l '^complete ' "$W/logs/$tag".*.log | wc -l) == 4 ]]; then return 0;fi
  if grep -qs 'Traceback' "$W/logs/go.log" "$W/logs/$tag".*.log;then return 1;fi
  sleep 2
 done
 return 2
}
sha256sum -c "$W/mechanisms.sha256"
await_phase scheduled
bash "$V/four.sh" aux1 isolate3.py first1 features1 pay1 first2 first3 first4
await_phase after2
bash "$V/four.sh" aux2 isolate3.py features2 pay2
bash "$V/four.sh" longopen long3.py open
await_phase after3
bash "$V/four.sh" aux3 isolate3.py features3 pay3
await_phase after4
bash "$V/four.sh" aux4 isolate3.py features4 pay4
bash "$V/four.sh" longfeedback long3.py full late yoked
echo finished
