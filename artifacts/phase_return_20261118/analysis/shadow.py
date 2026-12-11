"""Compare six policy heads on identical frozen-parent histories without intervening in the game."""
import concurrent.futures
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
ROOT=STUDY.parents[1]
sys.path[:0]=[str(STUDY/'evaluation'),str(STUDY/'learning'),str(STUDY/'model'),str(ROOT)]
from development_feedback import read_game, SEEDS
from evaluate import NATIVE, CONTRACT
from phase_runtime import PhasePolicy, PhaseMatch

def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')

def collect(split,scene):
    if split=='fresh':
        assert json.loads((STUDY/'model/deploy/frozen.json').read_text())['status']=='frozen'
    rows, outcome = read_game(split,'injured_parent_172',scene)
    manifest=json.loads((STUDY/'evaluation'/f'{split}_manifest.json').read_text())
    scenario=manifest['episodes'][scene-1]
    policy=PhasePolicy.parent()
    states=[]
    with tempfile.TemporaryDirectory(dir=HERE) as work:
        match=PhaseMatch(scenario,manifest['env_args'],work,json.loads(CONTRACT.read_text()),policy,plan='injured',rng_seed=scenario['sc2_seed'])
        try:
            for expected in rows:
                row,_=match.step(deterministic=True)
                names=['before_sha256','actions','base_actions','masks','owner','target','option_end','native_submissions','phase_eligible','reward_env']
                if row['owner'] is not None:
                    names+=['parent_hidden_after_sha256','parent_hidden_before_sha256','parent_owner_action']
                assert all(row[key]==expected[key] for key in names),(scene,row['step'],names)
                if not row['phase_eligible']:
                    continue
                data=policy.last
                states.append(dict(step=row['step'],invocation=row['invocation'],owner=row['owner'],target=row['target'],
                                   cd=row['owner_cd'],bound=row['bound_target_action'],parent=row['owner_action'],
                                   mask=row['masks'][row['owner']],hidden=data['hidden'].tolist(),base_logits=data['base_logits'].tolist()))
            assert match.done and match.steps==len(rows)
        finally:
            match.close()
    folder=HERE/'shadow_states'/split
    folder.mkdir(exist_ok=True,parents=True)
    dump(folder/f'{scene:03d}.json',dict(scene=scene,steps=len(rows),sc2_seed=scenario['sc2_seed'],outcome=outcome,states=states))

def pool(split):
    env=dict(os.environ,SC2PATH=str(ROOT/'StarCraftII'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    def worker(scene):
        path=HERE/'shadow_states'/split/f'{scene:03d}.json'
        if path.exists(): return
        with (HERE/f'shadow_{split}_{scene:03}.log').open('w') as stream:
            subprocess.run([str(NATIVE),str(Path(__file__).resolve()),'collect',split,str(scene)],cwd=ROOT,env=env,check=True,stdout=stream,stderr=subprocess.STDOUT)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(worker,range(1,9 if split=='development' else 17)))

def score(split):
    profiles={}
    for kind in ('control','revised'):
        for seed in SEEDS:
            p=PhasePolicy.load(STUDY/'learning'/kind/f'seed-{seed}'/'policy.json')
            profiles[f'{kind}_{seed}']=p
    output={}
    for path in sorted((HERE/'shadow_states'/split).glob('*.json')):
        evidence=json.loads(path.read_text())
        states=evidence['states']
        first={}
        for row in states:
            first.setdefault(row['invocation'],row)
        scene={}
        for subset,items in (('first',list(first.values())),('all',states)):
            counts=dict(eligible=len(items),parent=0,**{name:0 for name in profiles})
            for row in items:
                h=np.asarray(row['hidden'],dtype=np.float32)
                raw=np.asarray(row['base_logits'],dtype=np.float32)
                mask=np.asarray(row['mask'],dtype=bool)
                target=row['bound']
                assert mask[target] and int(np.argmax(np.where(mask,raw,-1e9)))==row['parent']
                counts['parent']+=int(row['parent']==target)
                for name,head in profiles.items():
                    correction=head.weight@h+head.bias
                    logits = raw+correction[:11]
                    logits[target] += correction[11]
                    counts[name]+=int(int(np.argmax(np.where(mask,logits,-1e9)))==target)
            scene[subset]=counts
        output[evidence['scene']]=scene
    assert len(output)==(8 if split=='development' else 16)
    totals={g:{k:sum(scene[g][k] for scene in output.values()) for k in next(iter(output.values()))[g]} for g in ('first','all')}
    dump(HERE/f'{split}_shadow.json',dict(split=split,totals=totals,per_scene=output,
            unit='identical eligible frozen-parent state and recurrent hidden per invocation; each count is how often the greedy policy would select the bound target, with no new environment transition'))
    print(totals)

if __name__=='__main__':
    mode, split = sys.argv[1:3]
    if mode=='pool':pool(split)
    elif mode=='collect':collect(split,int(sys.argv[3]))
    elif mode=='score':score(split)
    else:raise ValueError(mode)
