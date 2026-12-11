"""Development-only paired outcomes; never inspect evaluation scenario results here."""
from collections import Counter
import gzip
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent

def read(p):
    with gzip.open(p,'rt') as f:return json.load(f)

def summary():
    counts=Counter(); strata={}; selected={}
    for p in sorted((HERE/'shards').glob('*.gz')):
        s=read(p); c=Counter(games=1,baseline_steps=s['baseline_steps'],windows=len(s['opportunities']))
        for w in s['opportunities']:
            branches=w['branches']; rule=branches[str(w['strong'])]; alternatives=[(a,r) for a,r in branches.items() if int(a)!=w['strong']]
            c['n_directions']+=len(branches);c['forks']+=len(alternatives);c['strong_unknown']+=not rule['known'];c['strong_joint']+=rule['joint']
            c['any_joint']+=any(z['joint'] for z in branches.values())
            c['any_joint_alive']+=any(z['joint'] and z['alive4'] for z in branches.values())
            c['potential_joint_gain']+=not rule['joint'] and any(z['joint'] for a,z in alternatives)
            c['potential_joint_loss']+=rule['joint'] and any(not z['joint'] for a,z in alternatives)
            supporters={}
            for a,z in alternatives:
                if rule['known'] and z['known'] and rule['alive4'] and z['alive4']:
                    if not rule['joint'] and z['joint'] and z['hp4']>=rule['hp4']: kind='gain_without_hp_loss'
                    elif rule['joint'] and not z['joint'] and rule['hp4']>=z['hp4']: kind='keep_rule'
                    elif not rule['joint'] and z['joint'] and z['hp4']<rule['hp4']: kind='gain_with_hp_cost'
                    elif rule['joint']==z['joint'] and z['hp4']==rule['hp4']:kind='same'
                    else: continue
                    supporters.setdefault(kind,(int(a),z))
            for kind,(a,z) in supporters.items():
                c[kind]+=1
                strata.setdefault(kind,set()).add(s['seed'])
                raw={k:{m:x[m] for m in ('actual','returned','joint','alive4','observed_coverage','hp4','outcome')} for k,x in ((w['strong'],rule),(a,z))}
                selected.setdefault(kind,[])
                if len(selected[kind]) < 8:
                    selected[kind].append(dict(source=s['source'],seed=s['seed'],step=w['step'],owner=w['owner'],target=w['target'],strong=w['strong'],alt=a,
                     standing=w['inputs']['standing'],projected=w['inputs']['projected'],margins=w['inputs']['margins'],outcomes=raw))
        counts.update(c)
    return dict(counts=counts,scenes_by_example_type={k:len(v) for k,v in strata.items()},examples=selected)

if __name__=='__main__':
    x=summary();print(json.dumps(x,ensure_ascii=False,separators=(',',':')))
