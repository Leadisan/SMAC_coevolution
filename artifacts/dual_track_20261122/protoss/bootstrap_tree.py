"""Check stability of the existing tree on development games; do not change the frozen checkpoint."""
from collections import Counter,defaultdict
from pathlib import Path
import random
from runner import HERE,native,BASE
from fit_tree import ARMS,CHECK,TRAIN,ARCH,OLD,SPEC,folder,build,evaluation,leaf

def branch_full(case,tree):
    options=[]
    for event in case.get('events',[]):
        score=leaf(tree,event['f'])['value']
        if score>0:options.append((event['step'],-score,event['arm'],event))
    if not options:return None
    first=min(y[0] for y in options)
    return max((y[3] for y in options if y[0]==first),key=lambda r:(leaf(tree,r['f'])['value'],r['arm']))

def score(rows,tree,full):
    detail=[]
    for case in full:
        selected=branch_full(case,tree)
        detail.append(dict(seed=case['seed'],baseline=case['baseline'],result=selected['alternative'] if selected else case['baseline'],arm=selected['arm'] if selected else None))
    return dict(offers=evaluation(rows,tree),fully_paired=dict(n=len(detail),accepted=sum(r['arm'] is not None for r in detail),gains=sum(r['result']=='win' and r['baseline']!='win' for r in detail),losses=sum(r['result']!='win' and r['baseline']=='win' for r in detail),wins=sum(r['result']=='win' for r in detail),baseline_wins=sum(r['baseline']=='win' for r in detail)),fully_paired_rows=detail)

def nodes(tree):
    if 'feature' not in tree:return []
    return [(tree['feature'],tree['threshold']),*nodes(tree['left']),*nodes(tree['right'])]

def main():
    packet=native.read(HERE/'tree_training.json')
    train=defaultdict(list);heldout=[]
    for v in packet['rows']:
        if v['split'] in TRAIN:train[v['seed']].append(v)
        elif v['split'] in CHECK:heldout.append(v)
    seeds=sorted(train);hd={v['seed'] for v in heldout}
    full=[]
    for s in CHECK:
        m=native.read(OLD/'manifests'/f'{s}.json')
        for i,ep in enumerate(m['episodes'],1):
            dirs=[folder(OLD,s,arm,i) for arm in ARMS]
            if not all(dirs):continue
            if s.startswith('arch_'):
                k=s[5:]
                if 'colossus' in ep['episode_config']['team_gen']['ally_team']:
                    pt=folder(SPEC,k,'covered_blend',i) or folder(ARCH,k,'covered_blend',i)
                else:pt=folder(ARCH,k,'four_unit',i)
            else:pt=folder(OLD,s,BASE,i)
            if pt:
                e=native.read(pt/'result.json')['episode'];assert e['sc2_seed']==ep['sc2_seed'];full.append(dict(seed=e['sc2_seed'],baseline=e['outcome'],events=[v for v in heldout if v['seed']==e['sc2_seed']]))
    ref=native.read(HERE/'tree.json')['tree']
    output=dict(n_train_scenes=len(seeds),n_unseen_dev_scenes_with_opportunity=len(hd),heldout_candidates=len(heldout),reference=score(heldout,ref,full),replicas={},method='sample 40 whole development openings per replica with replacement; sampled duplicate contributes same original per-scene weight; actual paired full returns for every observed branch. Independent two-package reconstruction only includes games with both whole branch results.')
    for seed in (31,53,79):
        rng=random.Random(seed);draw=rng.choices(seeds,k=len(seeds));samples=[dict(v) for j in draw for v in train[j]]
        t=build(samples);output['replicas'][str(seed)]=dict(tree=t,features=nodes(t),training_unique=len(set(draw)),**score(heldout,t,full))
    native.write(HERE/'tree_seed_stability.json',output)
    for seed,v in output['replicas'].items():print(seed,v['features'],v['offers'],v['fully_paired'])
if __name__=='__main__':main()
