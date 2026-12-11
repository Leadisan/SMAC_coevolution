"""Evaluate saved 24,576-step weights after the main native diagnostic releases SC2."""
import json
import time
import numpy as np
import torch
from paper_coev.diagnostics.lower_learning_20261210 import OUT, DEVICE, AuditRunner, sha
from paper_coev.networks import RecurrentCTDEActorCritic
from paper_coev.protocol import paired_stats, save_json
from paper_coev.vec_env import SubprocSMACVecEnv


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    final = json.loads((OUT/'summary.json').read_text())
    assert final['status'] == 'complete'
    from baselines.resource_gate import require_idle
    gate = require_idle()
    arms = ['ppo_original','ppo_unsoftened','ppo_unsoftened_potential']
    checkpoints = {a:OUT/a/'snapshots/step_24576.pt' for a in arms}
    assert all(p.exists() for p in checkpoints.values())
    panel = json.loads((OUT/'panel48.json').read_text())
    reference = json.loads((OUT/'evals/bc_greedy.json').read_text())
    save_json(OUT/'midpoint_protocol.json', dict(gate=gate, selected_step=24576,
                selection='common half-budget checkpoint, no best-checkpoint selection',
                panel_sha256=panel['sha256'], policy_mode='greedy', n_envs=12, device='cpu'))
    vec = SubprocSMACVecEnv(12, base_seed=610100)
    results = {}
    started = time.time()
    try:
        for arm,path in checkpoints.items():
            torch.manual_seed(610909); np.random.seed(610909)
            model,_ = RecurrentCTDEActorCritic.load(path, DEVICE)
            runner = AuditRunner(model, 12, DEVICE)
            result = vec.evaluate_panel(panel, runner, deterministic=True, strict_restart=True)
            result.update(checkpoint=str(path), checkpoint_sha256=sha(path), deterministic=True,
                          action_audit=runner.stats())
            pair = paired_stats(reference, result)
            save_json(OUT/'evals'/f'{arm}_midpoint_greedy.json', result)
            results[arm] = dict(n=result['n'], wins=result['wins'], vs_bc=pair)
            print('MIDPOINT', arm, results[arm], flush=True)
    finally:
        vec.close()
    save_json(OUT/'midpoint_summary.json', dict(status='complete', elapsed_s=time.time()-started,
                evaluation_games=144, results=results))


if __name__ == '__main__':
    main()
