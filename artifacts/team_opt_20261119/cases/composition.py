"""Audit that each component stays equivalent to its original until the other's first intervention."""
from collections import Counter
import json,sys
from pathlib import Path
from dev_hooks import game,EVAL,HERE
target=sys.argv[1:] or ['D1','D2']
acc=Counter();cases=[]
for split in target:
    for i in range(1,65):
        rows,ep=game(split,'guarded_spacing',i)
        guard,ge=game(split,'front_guard',i)
        space,se=game(split,'beam_spacing',i)
        base,be=game(split,'split_muster',i)
        outcomes=[x['outcome'] for x in (be,ge,se,ep)]
        assert len({x['initial_state_sha256'] for x in (ep,ge,se,be)})==1
        traces={'guard':(guard,ge), 'space':(space,se)}
        added={'guard':lambda t:t['beam_changed'],'space':lambda t:t['guard']}
        for name,(ref,res) in traces.items():
            diff=next((j for j,r in enumerate(rows) if added[name](r['tactic'])),None)
            if diff is None:
                assert len(ref)==len(rows) and outcomes[-1]==res['outcome']
            for j,(r,q) in enumerate(zip(rows,ref)):
                if diff is not None and j>diff:break
                assert r['before']==q['before'] and r['masks']==q['masks'] and r['p0']==q['p0'],(name,ep['sc2_seed'],j+1)
                if j==diff:break
                assert r['actions']==q['actions'],(name,ep['sc2_seed'],j+1)
        g=[r['step'] for r in rows if r['tactic']['guard']]
        b=[r['step'] for r in rows if r['tactic']['beam_changed']]
        conflicts=sum(r['tactic']['same_actor_competition'] for r in rows)
        assert len(g)<=1
        acc.update(scenes=1,guard_any=bool(g),spacing_any=bool(b),both=bool(g and b),on_same_frame=len(set(g)&set(b)),different_proposals_for_same_actor=conflicts,
                   changed_win=(outcomes[0]=='win')!=(outcomes[-1]=='win'))
        if g or b:cases.append(dict(seed=ep['sc2_seed'],split=split,order=['base','guard','space','both'],outcomes=outcomes,guard_steps=g,spacing_steps=b,conflicts=conflicts))
dest=HERE/'combination_dev_audit.json'
result=dict(counts=acc,cases=cases);dest.write_text(json.dumps(result,separators=(',',':')))
print(dict(acc))
for r in cases:
 if (r['outcomes'][0]=='win')!=(r['outcomes'][-1]=='win'):
    print(r['seed'],r['outcomes'],r['guard_steps'],len(r['spacing_steps']))
