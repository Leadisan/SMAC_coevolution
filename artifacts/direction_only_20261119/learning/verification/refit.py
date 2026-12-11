"""Recompute frozen checkpoint content and development actions from signed branch shards."""
from pathlib import Path
import sys
import numpy as np
import torch

LEARN=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(LEARN),str(LEARN/'relative')]
import train
import fit
from summary import summarize_relative
from reachable_pair import extract as extended_extract

def verify(round_id):
    work=LEARN/f'round_{round_id:03}'
    proof=train.read(work/'freeze.json'); groups=proof['data_sha256']; cases=train.load_cases(groups)
    contract=LEARN.parent/'model'/f'r{round_id:03}'/'contract.json'
    assert train.digest(contract)==proof['contract_sha256']
    fit_ids=set(proof['train_scene_ids']); valid_ids=set(proof['validation_scene_ids'])
    assert not fit_ids & valid_ids and fit_ids|valid_ids=={c['scene'] for c in cases}
    if round_id==2:
        weight,distance=fit.auxiliary(groups)
        mapped={(s['scene'],s['step']):s for s in cases}
        for name,sha in proof['displacement_sources'].items():
            side=LEARN.parent/name
            assert train.digest(side)==sha
            for key,entry in fit.openz(side)['samples'].items():
                if entry['physical_distance'] is not None:
                    distance[tuple(map(int,key.split(':')))]=min(1.,max(0.,entry['physical_distance']/entry['nominal_step_distance']))
        for name in groups:
            g=fit.openz(LEARN.parent/name)
            for o in g['opportunities']:
                mapped[(g['seed'],o['step'])]['features']=extended_extract(o['payload'],o['owner'],o['target'],o['lower'],o['inputs'],o['prev_public'])
    full=[c for c in cases if c['scene'] in fit_ids];dev=[c for c in cases if c['scene'] in valid_ids]
    assert len(full)==proof['train_cases'] and len(dev)==proof['validation_cases']
    results={};c=train.read(contract)
    for arm in ('control','revised'):
        for seed in train.SEEDS:
            root=work/arm/f'seed-{seed}'
            if round_id==1:
                params,_,_=train.train(full,seed,train.decision_for(c,arm));card,rows=train.summarize(dev,params)
            else:
                params,Count=fit.fit(full,weight,distance,seed,arm,c);card,rows=summarize_relative(dev,params)
            assert params==train.read(root/'policy.json')
            actual=train.read(root/'validation_choices.json')
            assert len(rows)==len(actual)
            for a,b in zip(rows,actual):
                assert a['scene']==b['scene'] and a['step']==b['step'] and a['choice']==b['choice']
                assert a['choice'] in a['observed'] and len(a['observed'])>=2 and all(2<=k<=5 for k in a['observed'])
            results[f'{arm}_{seed}']=dict(policy_sha256=train.digest(root/'policy.json'),verified_dev_choices=len(rows),fixes=card['fixes'],regressions=card['regressions'])
    return dict(policies=results,train_cases=len(full),held_cases=len(dev),source_shards=len(groups))

if __name__=='__main__':
    torch.set_num_threads(1)
    out={f'R{r:03d}':verify(r) for r in [1,2]}
    train.save(LEARN/'verification'/'audit.json',dict(scope='Exact identical refit on frozen source data and developer actions, no independent evaluation access',rounds=out))
    print('12 checkpoint payloads and all developer choices matched')
