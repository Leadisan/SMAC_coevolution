set -euo pipefail
source paper_coev/craft_p3/env.sh
for tag in foundation longcontrol scheduled after2 after3 after4 aux1 aux2 aux3 aux4 longopen longfeedback;do
 for g in {0..3};do grep -q '^complete ' "$W/logs/$tag.$g.log";done
done
verify_all(){
 env -u LD_LIBRARY_PATH -u JAX_PLATFORMS -u XLA_FLAGS baselines/.venv-marl/bin/python -Bu "$V/verify3.py"
}
verify_all
bash "$V/four.sh" blind eval3.py
verify_all
"$P" -Bu "$V/score3.py"
date -Is
