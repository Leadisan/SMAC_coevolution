"""Preserve evaluation-only checkpoints from the diagnostic's atomic resume files.

Bounded lifetime, no simulator, no writes outside the diagnostic run directory.
"""
import copy
import json
from pathlib import Path
import time
import torch

ROOT = Path('/home/ubuntu/yunpan/RSI-STAR')
OUT = ROOT/'paper_coev/runs/lower_learning_diagnostic_20261210'
ARMS = ['ppo_original', 'ppo_unsoftened', 'ppo_unsoftened_potential']
torch.set_num_threads(1)
template = torch.load(ROOT/'paper_coev/runs/v2_protoss_400k_s101/shared_llm_prior_bc/model_final.pt', map_location='cpu', weights_only=False)
records = []
deadline = time.monotonic() + 45*60
while time.monotonic() < deadline:
    for arm in ARMS:
        path = OUT/arm/'resume_state.pt'
        if not path.exists():
            continue
        try:
            payload = torch.load(path, map_location='cpu', weights_only=False)
        except FileNotFoundError:
            continue
        steps = int(payload['total_steps_done'])
        target = OUT/arm/'snapshots'/f'step_{steps}.pt'
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        data = copy.deepcopy(template)
        data['state_dict'] = payload['model_state']
        data['metadata'] = dict(skill_name=arm, seed=610101, env_steps_trained=steps,
                                evaluation_only=True, original_resume=str(path))
        torch.save(data, target)
        records.append(dict(arm=arm, steps=steps, path=str(target)))
        (OUT/'snapshot_manifest.json').write_text(json.dumps(records, indent=2)+'\n')
        print('SNAPSHOT', arm, steps, flush=True)
    if all((OUT/a/'model_final.pt').exists() for a in ARMS):
        print('SNAPSHOTS_COMPLETE', flush=True)
        break
    time.sleep(5)
else:
    raise TimeoutError('Diagnostic checkpoint watcher reached its time limit')
