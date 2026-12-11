"""Inspect path clearance, measured short steps and paired choice repairs in whole held development scenes."""
import gzip,json,sys
from collections import Counter
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(HERE))
from train import STUDY,SEEDS,read,save,held
from reachable_pair import NAMES,extract

def openz(f):
    with gzip.open(f,'rt') as stream:return json.load(stream)

def main(r):
    rnd=HERE/f'round_{r:03d}';cut=read(rnd/'freeze.json'); original={}
    for filename in cut['data_sha256']:
        p=STUDY/filename; raw=openz(p)
        if not held(raw['seed']):continue
        distances=openz(p.parent.parent/'distance_shards'/p.name)['samples']
        for s in raw['opportunities']:
            xx=extract(s['payload'],s['owner'],s['target'],s['lower'],s['inputs'],s['prev_public'])
            ds={a:distances[f"{raw['seed']}:{s['step']}:{a}"] for a in s['lower']}
            original[(raw['seed'],s['step'])]=(xx,ds)
    groups={}
    cidx=NAMES.index('forward_ally_gap')
    for arm in ('control','revised'):
        for seed in SEEDS:
            path=rnd/arm/f'seed-{seed}';params=read(path/'policy.json');geom=params['pair_model']['contact']
            cats={}; cal=Counter()
            for row in read(path/'validation_choices.json'):
                key=(row['scene'],row['step']);xx,ds=original[key]
                strong,choice=row['strong'],row['choice']
                v=row['observed'][str(strong)];w=row['observed'][str(choice)]
                short=ds[strong]['physical_distance']
                groupsize=['all','changed' if strong!=choice else 'retained']
                if xx[strong][cidx]<=0 and any(x[cidx]>0 for x in xx.values()):groupsize.append('front_blocked_clear_option')
                if short is None:groupsize.append('strong_distance_unknown')
                else:groupsize.append('strong_under_one' if short<1. else 'strong_at_least_one')
                for name in groupsize:
                    c=cats.setdefault(name,Counter());c.update(n=1,changed=strong!=choice,fix=w[0]>v[0],reg=w[0]<v[0],
                        strong_J=v[0],selected_J=w[0],strong_actual=v[2],selected_actual=w[2],strong_loss=v[3],selected_loss=w[3],strong_dead=v[4],selected_dead=w[4])
                for a,x in xx.items():
                    d=ds[a];dist=d['physical_distance'];cap=d['nominal_step_distance']
                    if dist is None:cal['unknown']+=1;continue
                    f=1/(1+np.exp(-np.clip(np.asarray(x)[geom['indices']]@geom['v']+geom['bias'],-30,30)))
                    cal.update(n=1, baseline_abs_error=abs(cap-dist), learned_abs_error=abs(f*cap-dist), short=dist<1.,
                               predicted_short=int(f*cap<1.),true_positive_short=int(dist<1. and f*cap<1.))
            groups[f'{arm}_{seed}']=dict(categories=cats,distance_holdout=cal)
    save(rnd/'contact_holdout.json',dict(scope='Internal fit hold-out, whole scenes, no independent test cases. Distances with dead/missing successor are unknown.',models=groups))
if __name__=='__main__':main(int(sys.argv[1]))
