from last_join_test import wrapped
from assess import HERE,game
from experiment import native
import json

def shot(row,next_row,a):
    u=row['allies'].get(a);v=next_row['allies'].get(a)
    return u and v and v[4]>max(0.,u[4]-8)+.5

def measure(rows,step,a):
    sub=rows[step-1:step+4];shots=[j+1 for j,(x,y) in enumerate(zip(sub,sub[1:])) if shot(x,y,a)]
    return dict(first_shot=shots[0] if shots else None,total=sum(1 for _ in shots))
if __name__=='__main__':
    frozen=native.read(HERE/'last_join_frozen_opportunities.json')['opportunities'];result={}
    for s,scenes in frozen.items():
        m=native.read(native.manifest(s));v=[]
        for r in scenes:
            i=r['scene'];c=game(s,'last_window_join',i,True)
            if not c:continue
            be,bt=wrapped(s,i,m['episodes'][i-1]['episode_config']['team_gen']['ally_team']);ce,ct=c;j=r['step']-1
            assert all(x['before']==y['before'] and x['actions']==y['actions'] for x,y in zip(bt[:j],ct[:j]));assert bt[j]['before']==ct[j]['before'];assert bt[j]['actions']!=ct[j]['actions']
            v.append(dict(**r,baseline=be['outcome'],candidate=ce['outcome'],old_shots=measure(bt,r['step'],r['actor']),new_shots=measure(ct,r['step'],r['actor'])))
        result[s]={'n':len(v),'expected':len(scenes),'pairs':v,'base':sum(r['baseline']=='win' for r in v),'candidate':sum(r['candidate']=='win' for r in v),'old_shots':sum(r['old_shots']['total'] for r in v),'new_shots':sum(r['new_shots']['total'] for r in v)}
    if all(q['n']==q['expected'] for q in result.values()):(HERE/'reports'/'last_survivor_transfer.json').write_text(json.dumps(result,indent=1)+'\n')
    print({s:{k:v for k,v in r.items() if k!='pairs'} for s,r in result.items()})
