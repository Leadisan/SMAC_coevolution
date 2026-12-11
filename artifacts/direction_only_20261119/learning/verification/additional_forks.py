"""Directional diagnostics on newly generated developmental forks beyond the R002 fitting cohort."""
import gzip,json,sys
from collections import Counter
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(HERE))
from train import STUDY,SEEDS,read,save,held
from reachable_pair import extract,choose

def run():
    folder=STUDY/'data/expansion'; episodes=read(folder/'manifest.json')['episodes'][192:]
    assert len(episodes)==128
    rnd=HERE/'round_002';data={}
    for arm in ('control','revised'):
        for seed in SEEDS:
            data[f'{arm}_{seed}']=(read(rnd/arm/f'seed-{seed}'/'policy.json'),Counter(),Counter())
    n_windows=0; scenes_with_windows=0
    miss=[]
    for e in episodes:
        p=folder/'shards'/f"{e['sc2_seed']}.json.gz"
        with gzip.open(p,'rt') as f:g=json.load(f)
        n_windows+=len(g['opportunities']); scenes_with_windows+=bool(g['opportunities'])
        for o in g['opportunities']:
            weight=1./o.get('selection_probability',1.)
            complete=held(g['seed'])
            assert not complete or weight==1.
            x=extract(o['payload'],o['owner'],o['target'],o['lower'],o['inputs'],o['prev_public']);strong=o['strong'];base=o['branches'][str(strong)]
            choices={}
            for arm,(params,weighted,allfork) in data.items():
                a,scores=choose(params,x,strong);z=o['branches'][str(a)]
                choices[arm]=a
                stats={'n':1,'switch':a!=strong,'fix':z['joint'] and not base['joint'],'reg':base['joint'] and not z['joint'],'candidate_J':z['joint'],'strong_J':base['joint'],'actual_diff':int(z['actual'])-int(base['actual']),
                       'loss_diff':z['loss4']-base['loss4'],'dead_diff':int(base['alive4'])-int(z['alive4'])}
                for k,v in stats.items():weighted[k]+=float(v)*weight
                if complete:
                    allfork.update(stats)
            if all(not o['branches'][str(choices[f'revised_{s}'])]['joint'] for s in SEEDS) and any(z['joint'] and z['alive4'] for z in o['branches'].values()):
                miss.append(dict(scene=g['seed'],step=o['step'],owner=o['owner'],target=o['target'],strong=strong,choices=choices,
                                 weight=weight,branches={a:{k:z[k] for k in ('known','actual','returned','joint','alive4','loss4','reason')} for a,z in o['branches'].items()}))
    out=dict(scope='Only 128 additional training/development scene seeds unused by R002. Due to differential inclusion after scene 64, all-purpose counts use inverse branch-inclusion weights; fully sampled SHA-held strata shown separately. Do not present as the independent confirmation or exact wins.',design='R002 folds and policies remained frozen; single direction intervention from strong controller prefixes; common frozen strong continuation.',raw_opportunities=n_windows,scenes_with_opportunities=scenes_with_windows,results={a:{'weighted':v,'fully_sampled_sha':w} for a,(_,v,w) in data.items()},all_seeds_missed_fix=miss)
    save(rnd/'additional_developer_forks.json',out)
    print('development-only',[(a,round(v['weighted']['fix'],1),round(v['weighted']['reg'],1)) for a,v in out['results'].items()])
if __name__=='__main__':run()
