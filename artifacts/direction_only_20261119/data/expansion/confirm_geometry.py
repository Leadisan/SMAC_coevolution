"""Replicate the primary development-only collision/reroute diagnostic on fully sampled new scenes."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
from clear_route import evaluate, record, read, rule_choice


def run():
    allrows=[];counts=Counter(); side=read(HERE/'step_distance.json.gz')['samples'];complete=sorted((HERE/'shards').glob('*.gz'))
    for f in complete:
        scene=read(f)
        if not scene['whole_scene']:continue
        counts['whole_scenes']+=1
        for w in scene['opportunities']:
            strong=w['strong'];gaps={};
            for a in w['branches']:
                d=side[f"{w['seed']}:{w['step']}:{a}"]['physical_distance'];gap=record(w,a,0.)['ally_gap'];gaps[int(a)]=gap
                if d is not None:
                    label='overlap' if gap<=0 else 'clear';counts[label]+=1;counts[label+'_short']+=d<1
            free=[a for a in w['lower'] if gaps[a]>0];chosen=strong
            if gaps[strong]<=0 and free:
                u=w['inputs']; inputs=dict(lower=free,projected={int(k):v for k,v in u['projected'].items()},margins={int(k):v for k,v in u['margins'].items()});chosen=rule_choice(inputs,np.asarray(w['base_logits']),True)
            allrows.append(dict(seed=w['seed'],changed=chosen!=strong,base=w['branches'][str(strong)],alt=w['branches'][str(chosen)]))
    out=dict(source='Fully sampled expansion training scenes only: subset includes 1–64 and all hash-assigned validation scenes. Training/development evidence, not independent final stage.',counts=counts,outcomes_all=evaluate(allrows),outcomes_changed=evaluate([z for z in allrows if z['changed']]))
    with (HERE/'geometry_replication.json').open('x') as f:json.dump(out,f,indent=2);f.write('\n')
    print(dict(counts),out['outcomes_changed']['counts'])

if __name__=='__main__':run()
