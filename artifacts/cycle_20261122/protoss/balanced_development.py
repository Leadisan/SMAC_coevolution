"""Outcome-balanced diagnostic training, restricted to archival discovery. Never used as a rate estimate."""
from history import *
from collections import defaultdict
if __name__=='__main__':
 from random import Random
 rng=Random(53);queues={};summ={}
 selectors=[('deficit_opportunities.json',['recover_burst','recover_draw']),('last_pair_opportunities.json',['duo_primary','duo_chain']),('return_fire_case_selection.json',['turn_focus','turn_pulse']),('isolate_development_selection.json',['wave_press','wave_shoot'])]
 for f,arms in selectors:
    by=defaultdict(list);rs=native.read(HERE/'reports'/f)
    for r in rs:
        s,i=(r.get('s',r.get('panel')),r.get('i',r.get('scene'))) if isinstance(r,dict) else r
        if s not in ('arch_D','arch_V','arch_X','arch_Y'):continue
        x=archived(s[5:],i,'expanded')
        if x:by[x['outcome']=='win'].append((s,i))
    for vs in by.values():rng.shuffle(vs)
    ids=[v for pair in zip(by[False][:10],by[True][:10]) for v in pair];queues[f]=[(s,a,i) for s,i in ids for a in ['protected_quorum',*arms]];summ[f]=ids
 todo=list(dict.fromkeys(job for j in range(max(map(len,queues.values()))) for q in queues.values() if j<len(q) for job in [q[j]]))
 native.write(HERE/'warm_balanced_training.json',dict(workers=2,design=summ,jobs=todo,scope='Outcome-balanced archived DEVELOPMENT training pairs. Never interpret conditional percentage as overall win rate.'))
