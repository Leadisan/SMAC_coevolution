#!/bin/bash
# Launch the three feature arms. Usage: launch2.sh <workers per arm> <max updates>
# Each worker is restarted if it exits; the interpreter path is written out in full on purpose.
cd "$(dirname "$0")/../trials"
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export SC2PATH=/home/ubuntu/yunpan/RSI-STAR/StarCraftII PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/ubuntu/yunpan/RSI-STAR/SMAC_skills/sc2_skill_adapter/.venv/bin/python
TORCH=/home/ubuntu/yunpan/RSI-STAR/.venv-coevolution/bin/python
for arm in memless hist histshuf; do
  prior=$(cat "../rl/runs/$arm/prior.txt")
  for w in $(seq 1 "$1"); do
    RL_ARM=$arm setsid nohup bash -c "while true; do RL_ARM=$arm $PY ../rl/worker2.py $w 4 $prior >> ../rl/runs/$arm/w$w.log 2>&1; sleep 3; done" > /dev/null 2>&1 &
  done
  RL_ARM=$arm RL_SNAP=100 setsid nohup $TORCH ../rl/train2.py "$2" > ../rl/runs/$arm/train.out 2>&1 &
done
echo "launched three arms with $1 workers each"
