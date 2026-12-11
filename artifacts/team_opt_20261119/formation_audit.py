"""Attribute changes to the right agents and tactical phase in two development sets."""
import gzip
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE/'eval'


def native(split,arm,i):
    p=EVAL/'games'/split/arm/f'{i:03d}'
    c=json.loads((p/'completion.json').read_text())
    d=p/str(c['attempt'])
    ep=json.loads((d/'result.json').read_text())['episode']
    with gzip.open(d/'trace.jsonl.gz','rt') as f:
        rows=[json.loads(s) for s in f]
    return ep,rows


def diagnose(arm):
    counts=Counter(); details=[]; roles=Counter(); phases=Counter(); outcomes=Counter()
    for split in ('D1','D2'):
        for i in range(1,65):
            b,br=native(split,'split_muster',i)
            c,cr=native(split,arm,i)
            assert b['initial_state_sha256']==c['initial_state_sha256']
            active=br[0]['tactic']['controller']=='muster_contact' and any(u[0]==4 for u in br[0]['allies'].values())
            counts['targeted']+=active
            first=None
            for x,y in zip(br,cr):
                assert x['before']==y['before'] and x['masks']==y['masks']
                if x['actions']!=y['actions']:
                    first=x,y
                    break
            if first is None:
                assert len(br)==len(cr) and b['outcome']==c['outcome']
                continue
            assert active
            x,y=first
            counts['changed_games']+=1
            delta=int(c['outcome']=='win')-int(b['outcome']=='win')
            outcomes[delta]+=1
            pairs=[]
            for j,(old,new) in enumerate(zip(x['actions'],y['actions'])):
                if old==new:continue
                kind=x['allies'][f'u{j}'][0]
                roles[kind]+=1
                pairs.append([j,kind,old,new])
            phase=y['tactic']['phase'];phases[phase]+=1
            details.append(dict(scene=i,split=split,seed=b['sc2_seed'],step=x['step'],base=b['outcome'],candidate=c['outcome'],phase=phase,changed=pairs))
    return dict(counts=counts,terminal_deltas=outcomes,first_phases=phases,first_roles=roles,cases=details)


if __name__=='__main__':
    data={arm:diagnose(arm) for arm in ('giant_screen','beam_spacing')}
    (HERE/'formation_dev_audit.json').write_text(json.dumps(data,indent=2)+'\n')
    for arm,r in data.items():print(arm,{k:v for k,v in r.items() if k!='cases'})
