# Delivery `#C-1`: BiCoSkill V2 Engine + Unified Official Baseline Bridges

Completed cleanly on CPU (`CUDA_VISIBLE_DEVICES=""`, **ZERO SC2**, **ZERO GPU**, **ZERO root-disk writes**, **66/66 protected legacy sources unchanged**, **zero modifications to `baselines/` existing files or `baselines/repos/`**).

---

## 1. Delivered Files

### A. `paper_coev/` V2 Core & Stageable Co-Evolution Engine
- `paper_coev/config.py`: Unified `SMACV2_ROOT` to clean `/home/ubuntu/yunpan/RSI-STAR/baselines/repos/smacv2` (`577ab5a2`); added pure high-contrast curricula (`pure_reflect`, `pure_surrounded`, `pure_with_rare`, `melee_heavy_curriculum`).
- `paper_coev/protocol.py`: Frozen `paired-smacv2-panels-v1` schema validator, `initial_state_hash`, `assert_paired` (requiring `strict_restart=True` + 100% matching `case_id`, `seed`, and `initial_state_hash`), and `paired_stats`.
- `paper_coev/sc2_worker_proc.py` & `paper_coev/vec_env.py`: `strict_restart=True` (`env._controller.restart()` per episode + `initial_state_hash` logging), pure curricula in `SMACv2EpisodeFactory`, and `baselines`-compatible `generate_frozen_panel`.
- `paper_coev/entity_networks.py` & `paper_coev/networks.py`: Scale-invariant permutation-equivariant `EntityCTDEActorCritic` (`arch="entity_ctde_v2"`, 7-dim fixed previous-action summary, dynamic entity slicing) supporting **zero-shot 5v5 → 6v6 / 8v8** across `SinglePolicyRunner`, `HierarchicalSkillRunner`, and `LLMOnlyPolicyRunner`.
- `paper_coev/distillation.py` & `paper_coev/ppo_trainer.py`: Episode-disjoint 80/20 BC distillation with validation early stopping, `weight_decay=1e-4`, temperature-scaled legal-action masking, calibrated validation normalized entropy `[0.35, 0.65]`, truthful `validation_action_acc`/`validation_v_loss`, and exact step-budget PPO (`cur_T` tail update without shrinking `rollout_len`).
- `paper_coev/qd_archive.py` & `paper_coev/upper_planner.py`: Multi-threshold QD coverage (`45%/55%/60%/65%`), exact Fisher significance + margin gate (`min_win_margin=4, max_p=0.15`) in `synthesize_grounded_planner`, high-contrast pure curricula in contracts, and **whole-bundle compact canonical JSON parity (`[0.95, 1.05]`)** with zero empirical leakage in `export_llm_prompt_bundle`.
- `paper_coev/run_coev_stage.py`: Stageable CLI (`init-panels`, `run-round0`, `run-round`, `eval-planners`) enabling live Gemini upper-level planning between rounds + equal-budget ablations (`fixed_multi_skill`, `same_backbone_rl`, `eureka_prior`, 2×2 causal cross-eval, Grounded vs Stale).
- `paper_coev/run_strict_ood.py`: Strict pre-training holdout OOD runner (`ood_roster`, `ood_spawn`, `ood_scale`) with `assert_ood_disjoint` anti-leakage verification.
- `paper_coev/smoke_v2_sc2.sh`: Post-`#L-14` real-SC2 2-minute verification script (20-game `strict_restart` 100% repeatability + 5v5→6v6 zero-shot SC2 + `eval_official_on_panel.py` smoke).

### B. `baselines/` New Recent-Baseline Launchers & Unified Panel Evaluator (Zero Edits to Existing Files)
- `baselines/launch_recent.py`: Clean GPU launcher for **DMAWM (ICML 2026)** (injecting `FilteredSMACv2Env`, WandB off, logging `real_env_steps` and `imagination_steps_total` separately, guaranteed final `ckpt/` save) and **R3DM (ICML 2025)** (`reward_imagine_steps=2` override, counting both `pretrain_env_steps` and `main_rl_steps`, clean `r3dm_checkpoint.pt` save).
- `baselines/eval_official_on_panel.py`: Unified `RequestRestartGame` frozen-panel evaluator for ALL 4 official baselines (`mappo`, `qmix`, `dmawm`, `r3dm`), outputting the exact same per-episode JSON + `initial_state_hash` schema as `BiCoSkill` for exact paired McNemar testing.
- `baselines/test_c1_bridges.py`: CPU unit tests covering `launch_recent.py --prepare-only` and real checkpoint save/reload + paired evaluation round-trips across all 4 official adapters.

---

## 2. CPU Verification Summary

- `paper_coev/test_paper_coev.py`: **11/11 PASSED** (including 5v5→6v6/8v8 zero-shot cross-scale, exact enemy permutation equivariance, zero state leakage to Actor, BC entropy calibration, whole-bundle parity `[0.95, 1.05]` + zero stale leakage, Fisher noise-rejection gate, `assert_paired` hash/strict-restart rejection, and OOD disjointness checks).
- `baselines/test_c1_bridges.py`: **2/2 PASSED** (DMAWM & R3DM `--prepare-only` model builds + real checkpoint save/reload & paired evaluation across `qmix`, `mappo` incl. `obs_rms`, `dmawm`, and `r3dm`).
- Direct CLI checks (`launch_recent.py dmawm/r3dm --prepare-only`, `run_coev_stage.py --help`, `run_strict_ood.py --help`): **ALL PASSED**.

---

## 3. Handoff Commands for GLM (Run ONLY After `#L-14` Completes & SC2 = 0)

```bash
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/home/ubuntu/yunpan/RSI-STAR/paper_coev/.tmp
export XDG_CACHE_HOME=/home/ubuntu/yunpan/RSI-STAR/paper_coev/.cache
export CUDA_CACHE_PATH=/home/ubuntu/yunpan/RSI-STAR/paper_coev/.cache/cuda
export TORCH_HOME=/home/ubuntu/yunpan/RSI-STAR/paper_coev/.cache/torch
export WANDB_MODE=disabled
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
MARL_PY=/home/ubuntu/yunpan/RSI-STAR/baselines/.venv-marl/bin/python
ROOT=/home/ubuntu/yunpan/RSI-STAR

# 1. Real SC2 V2 verification smoke (~2 min)
bash "$ROOT/paper_coev/smoke_v2_sc2.sh"

# 2. Freeze canonical protoss 5v5 panels (shared by BiCoSkill AND all 4 official baselines!)
PYTHONPATH="$ROOT" "$MARL_PY" -m paper_coev.run_coev_stage init-panels \
  --run-dir "$ROOT/paper_coev/runs/v2_protoss_400k_s101" --race protoss

# 3. Evaluate L-14 MAPPO & QMIX checkpoints on the exact same frozen test_in_dist_200 panel
"$MARL_PY" "$ROOT/baselines/eval_official_on_panel.py" \
  --algorithm mappo --checkpoint <L14_MAPPO_400K_MODEL_DIR> \
  --panel "$ROOT/paper_coev/runs/v2_protoss_400k_s101/panels/test_in_dist_200.json" \
  --output "$ROOT/baselines/runs/l14_protoss_400k_s101/eval_frozen_mappo_test200.json" --device 0

"$MARL_PY" "$ROOT/baselines/eval_official_on_panel.py" \
  --algorithm qmix --checkpoint <L14_QMIX_400K_MODEL_DIR> \
  --panel "$ROOT/paper_coev/runs/v2_protoss_400k_s101/panels/test_in_dist_200.json" \
  --output "$ROOT/baselines/runs/l14_protoss_400k_s101/eval_frozen_qmix_test200.json" --device 0

# 4. Run BiCoSkill V2 Round 0 (entity architecture) and pause for Gemini upper-level planning
PYTHONPATH="$ROOT" "$MARL_PY" -m paper_coev.run_coev_stage run-round0 \
  --run-dir "$ROOT/paper_coev/runs/v2_protoss_400k_s101" \
  --race protoss --total-budget 400000 --n-envs 12 --seed 101 --arch entity --device cuda
```
