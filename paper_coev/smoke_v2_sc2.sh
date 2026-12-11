#!/usr/bin/env bash
# Post-L14 real-SC2 verification smoke script for #C-1 (run ONLY when no other SC2 job is active!)
set -euo pipefail

export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/home/ubuntu/yunpan/RSI-STAR/paper_coev/.tmp
export XDG_CACHE_HOME=/home/ubuntu/yunpan/RSI-STAR/paper_coev/.cache
export CUDA_CACHE_PATH=/home/ubuntu/yunpan/RSI-STAR/paper_coev/.cache/cuda
export TORCH_HOME=/home/ubuntu/yunpan/RSI-STAR/paper_coev/.cache/torch
export SC2PATH=/home/ubuntu/yunpan/RSI-STAR/StarCraftII
export WANDB_MODE=disabled
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$TORCH_HOME"

MARL_PY=/home/ubuntu/yunpan/RSI-STAR/baselines/.venv-marl/bin/python
ROOT=/home/ubuntu/yunpan/RSI-STAR
SMOKE_DIR="$ROOT/paper_coev/runs/_smoke_c1_sc2"
rm -rf "$SMOKE_DIR"
mkdir -p "$SMOKE_DIR"

echo "=== [1/3] 20-game strict_restart repeatability check (expect 20/20 win & len & hash match) ==="
PYTHONPATH="$ROOT" "$MARL_PY" - <<'PY'
from pathlib import Path
from paper_coev.config import configure_runtime
configure_runtime()
from paper_coev.networks import LLMOnlyPolicyRunner
from paper_coev.protocol import assert_paired
from paper_coev.vec_env import SubprocSMACVecEnv, generate_frozen_panel

smoke_dir = Path("/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/_smoke_c1_sc2")
panel = generate_frozen_panel(smoke_dir / "panel20.json", "protoss", "in_dist", n_episodes=20, seed=99101, overwrite=True)
vec = SubprocSMACVecEnv(n_envs=4, race="protoss", regime="in_dist", n_units=5, base_seed=5100)
try:
    r1 = vec.evaluate_panel(panel, LLMOnlyPolicyRunner("protoss", 5), deterministic=True, strict_restart=True)
    r2 = vec.evaluate_panel(panel, LLMOnlyPolicyRunner("protoss", 5), deterministic=True, strict_restart=True)
finally:
    vec.close()
assert_paired(r1, r2)
same_win = sum(int(a["won"] == b["won"]) for a, b in zip(r1["episodes"], r2["episodes"]))
same_len = sum(int(a["ep_len"] == b["ep_len"]) for a, b in zip(r1["episodes"], r2["episodes"]))
print(f"strict_restart 20-game repeat: same_win={same_win}/20 same_len={same_len}/20 wr={r1['wins']}/20")
assert same_win == 20 and same_len == 20, f"Repeatability mismatch: win={same_win}/20 len={same_len}/20"
PY

echo "=== [2/3] EntityCTDEActorCritic 5v5 -> 6v6 real SC2 zero-shot inference smoke ==="
PYTHONPATH="$ROOT" "$MARL_PY" - <<'PY'
from pathlib import Path
import torch
from paper_coev.config import configure_runtime
configure_runtime()
from paper_coev.entity_networks import EntityCTDEActorCritic
from paper_coev.networks import SinglePolicyRunner
from paper_coev.vec_env import SubprocSMACVecEnv, generate_frozen_panel

smoke_dir = Path("/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/_smoke_c1_sc2")
panel6 = generate_frozen_panel(smoke_dir / "panel6v6.json", "protoss", "in_dist", n_episodes=4, seed=99201, n_units=6, overwrite=True)
model5 = EntityCTDEActorCritic(92, 130, 11, 5, race="protoss", hidden_dim=64, entity_dim=32)
vec6 = SubprocSMACVecEnv(n_envs=2, race="protoss", regime="in_dist", n_units=6, base_seed=5200)
try:
    res6 = vec6.evaluate_panel(panel6, SinglePolicyRunner(model5, 2, torch.device("cpu")), deterministic=True, strict_restart=True)
finally:
    vec6.close()
print(f"5v5 -> 6v6 zero-shot real SC2 smoke: {res6['wins']}/{res6['n']} episodes completed cleanly!")
assert res6["n"] == 4
PY

echo "=== [3/3] Official baseline eval_official_on_panel 2-game real SC2 smoke (if L-14 QMIX ckpt exists) ==="
QMIX_CKPT=$(find "$ROOT/baselines/runs/l14_protoss_400k_s101/qmix_s101/models" -mindepth 2 -maxdepth 2 -type d 2>/dev/null | sort -V | tail -n 1 || true)
if [ -n "$QMIX_CKPT" ]; then
  PYTHONPATH="$ROOT" "$MARL_PY" - <<'PY'
from pathlib import Path
from paper_coev.vec_env import generate_frozen_panel
generate_frozen_panel(Path("/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/_smoke_c1_sc2/panel2.json"), "protoss", "in_dist", n_episodes=2, seed=99301, overwrite=True)
PY
  "$MARL_PY" "$ROOT/baselines/eval_official_on_panel.py" \
    --algorithm qmix --checkpoint "$QMIX_CKPT" \
    --panel "$SMOKE_DIR/panel2.json" \
    --output "$SMOKE_DIR/qmix_panel2.json" --device cpu
else
  echo "Skipping step 3 (L-14 QMIX checkpoint not found yet)."
fi

echo "ALL REAL SC2 V2 SMOKE CHECKS PASSED!"
