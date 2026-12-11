"""Record both reinitialization and local observation checks for a named two-branch intervention."""
import json
from summary import P,rows,gettrace
from terminal_effects import window

def explained(st,i,arms,baseline):
    records={}; base=gettrace(st,baseline,i)
    for arm in [baseline,*arms]:
        if i not in rows(st,arm):continue
        other=gettrace(st,arm,i);dif=next((j for j,(v,w) in enumerate(zip(base,other)) if v['actions']!=w['actions']),None)
        if dif is None:assert len(base)==len(other)
        for x,y in zip(base[:dif+1 if dif is not None else None],other):assert x['allies']==y['allies'] and x['enemies']==y['enemies'] and x['masks']==y['masks']
        rr=rows(st,arm)[i];records[arm]=dict(seed=rr['seed'],scenario=rr['scenario'],initial=rr['initial'],steps=rr['steps'],outcome=rr['outcome'],first_difference=None if dif is None else dif+1,local=None if dif is None else window(other,dif+1),replay_sha=rr['replay_sha'])
    return records
if __name__=='__main__':
 out={'ready_R3':explained('R3',8,['first_contact','cooldown_cover','start_cover'],'champ'),'cooling_R4':explained('R4',12,['first_contact','cooldown_cover','start_cover','deny_return'],'support_shot')};(P/'startup_vs_continuation_native.json').write_text(json.dumps(out,indent=2))
