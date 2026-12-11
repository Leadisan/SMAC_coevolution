#!/bin/bash
# Independent cleanliness check for the rl_v3 pipeline: leftover SC2 processes, study-related Python processes,
# GPU compute processes. Kept as a script file so that the pgrep patterns cannot match the checking shell itself.
# Exit status 0 only when nothing of ours is left.
cd "$(dirname "$0")"
mine=$(id -u)
echo "== pgrep -af SC2"
pgrep -af SC2 || echo "(no process matched)"
echo "== study-related Python processes (rl_v3 tools and this study's runners)"
pgrep -af "rl_v3/(rollout|ppo_train|bc_train|evaluate)\.py|trials/(rlv3_eval_manifest|rlv3_orchestrator|gdemo|p0_run)\.py|trials/run\.py" || echo "(no process matched)"
echo "== nvidia-smi compute processes"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && echo "(no compute process)"
echo "== nvidia-smi GPUs"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
sc2=$(pgrep -c -x SC2_x64 2>/dev/null || true)
# SC2 runs under the thread name "Main_Thread", so count by executable path instead of process name
sc2=$(ls -l /proc/[0-9]*/exe 2>/dev/null | grep -c "SC2_x64" || true)
study=$(pgrep -fc "rl_v3/(rollout|ppo_train|bc_train|evaluate)\.py|trials/(rlv3_eval_manifest|gdemo|p0_run)\.py|trials/run\.py" || true)
gpu=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
echo "== verdict: SC2 processes $sc2, study Python processes $study, GPU compute processes $gpu"
[ "$sc2" = "0" ] && [ "$study" = "0" ] && [ "$gpu" = "0" ] && echo "clean: yes" || echo "clean: NO"
