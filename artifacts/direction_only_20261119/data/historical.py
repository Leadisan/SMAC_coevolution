"""Reconstruct the eleven originally diagnosed development observations without reusing them for holdout."""
import gzip
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import tempfile

from collect import BranchPolicy, CONTRACT, HERE, NATIVE, OLD, ROOT, RouteMatch, helpers, previous_positions, read, write
from route_runtime import rule_choice

PREVIOUS = ROOT/'artifacts/closed_loop_step1_20261119'
SOURCE = OLD/'evidence'


def capture(arm, scene):
    reference_dir = PREVIOUS/'evaluation/games/development'/arm/f'scene-{scene:03d}'
    receipt = read(reference_dir/'completed.json')
    folder = reference_dir/f"attempt-{receipt['attempt']}"
    with gzip.open(folder/'trajectory.jsonl.gz','rt') as stream:
        reference = [json.loads(line) for line in stream]
    anchors = read(SOURCE/'anchors.json')
    steps = {case['step']:i for i, case in enumerate(anchors) if (case['arm'],case['scene'])==(arm,scene)}
    manifest=read(PREVIOUS/'evaluation/development_manifest.json'); config=manifest['episodes'][scene-1]
    mode='parent' if arm=='injured_parent_172' else 'heuristic'
    policy=BranchPolicy();policy.mode=mode
    dest=HERE/'historical';dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        match=RouteMatch(config,manifest['env_args'],tmp,read(CONTRACT),policy,plan='injured',rng_seed=config['sc2_seed']); previous=None
        try:
            assert match.initial_state_sha256==read(folder/'result.json')['episode']['initial_state_sha256']
            for step in range(1,max(steps)+1):
                before=match.payload;manager=helpers.memory_key(match.manager)
                row,_=match.step(); original=reference[step-1]
                assert manager==original['manager_sha256']
                for k in ('before_sha256','actions','owner','target','invocation','parent_hidden_before_sha256','parent_hidden_after_sha256','option_end','masks'):
                    assert row.get(k)==original.get(k),(scene,step,k)
                if step in steps:
                    i=steps[step]; lower=row['route_lower_moves']; assert lower==anchors[i]['directions']
                    strong=rule_choice(policy.inputs,policy.last['base_logits'],True)
                    options={}
                    for a in lower:
                        f=SOURCE/'games'/f'{i:02d}'/f'action-{a}'/'result.json'; r=read(f); z=r['stats']
                        assert r['anchor']['before_sha256']==row['before_sha256'] and r['anchor']['manager']==manager
                        hp4=z['fixed_window_hp'][-1]['ratio']; attack=bool(z['bound_reset_steps']); known=z['observed'] is not None and z['same_roster']
                        options[a]=dict(known=known,actual=z['safer'],returned=attack,joint=z['safer'] and attack,alive4=hp4>0,hp0=z['hp0'],hp4=hp4,
                            loss4=max(0.,z['hp0']-hp4),outcome=z['outcome'],accepted=z['accepted']=='accepted',displaced=z['position_changed'],observed_coverage=z['observed'],
                            standing_coverage=z['start'],ready_steps=z['bound_ready_steps'],reset_steps=z['bound_reset_steps'],reason=z['end'],same_roster=z['same_roster'],
                            evidence=str(f.relative_to(ROOT)),hash=r['archive']['replay_sha256'] if 'archive' in r else r['replay']['replay_sha256'])
                    x=dict(scene=scene,seed=config['sc2_seed'],scenario_sha=config['sha256'],step=step,owner=row['owner'],target=row['target'],lower=lower,strong=strong,
                        inputs=policy.inputs,payload={'state':before['state']},prev_public=previous,owner_tag=r['anchor']['owner_tag'],target_tag=r['anchor']['target_tag'],
                        before_sha256=row['before_sha256'],manager_sha256=manager,hidden_before_sha256=row['parent_hidden_before_sha256'],branches=options,**policy.encoded)
                    write(dest/f'anchor-{i:02d}.json.gz',dict(schema=1,source='historical_diagnostic_only',scene=scene,seed=config['sc2_seed'],scenario_sha=config['sha256'],
                               continuation='old minimum-exposure heuristic; distinct from primary strong-rule development dataset',opportunities=[x]))
                previous=previous_positions(before)
        finally:match.close()


def job(entry):
    scene,arm=entry
    path=HERE/'historical';path.mkdir(exist_ok=True)
    with (path/f'{scene}-{arm}.log').open('w') as stream:
        subprocess.run([str(NATIVE),str(Path(__file__).resolve()),str(scene),arm],env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),
                        cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)

if __name__=='__main__':
    if len(sys.argv)>1:capture(sys.argv[2],int(sys.argv[1]))
    else:
        cases=sorted({(x['scene'],x['arm']) for x in read(SOURCE/'anchors.json')})
        with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(job,cases))
