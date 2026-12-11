"""Compact first-action-divergence evidence, with visibility-safe four-step economics."""
from pathlib import Path
from collections import Counter
import json,sys
from assess import HERE,game

def calc(s,a,i):
    c=game(s,a,i,True);b=game(s,'four_unit',i,True)
    if c is None or b is None:return None
    ce,cr=c;be,br=b
    out=dict(seed=be['sc2_seed'],scene=i,original=be['outcome'],candidate=ce['outcome'])
    for j,(x,y) in enumerate(zip(cr,br)):
        assert all(x[k]==y[k] for k in ['before','p0','masks','allies','visible_enemies'])
        if x['actions']!=y['actions']:break
    else:return out
    old=y;new=x
    who={u:{'type':v[0],'hp_shield':round(v[2]+v[3],2),'cd':v[4],'original':old['actions'][int(u[1:])],'candidate':new['actions'][int(u[1:])]} for u,v in old['allies'].items() if new['actions'][int(u[1:])]!=old['actions'][int(u[1:])]}
    finish=min(j+4,len(cr)-1,len(br)-1);bs=br[finish];cs=cr[finish]
    def total(rows):return round(sum(t[2]+t[3] for t in rows.values()),2)
    out.update(step=j+1,bound=who,original_options=old['masks'],initial_composition={u:v[0] for u,v in br[0]['allies'].items()},ally_count=len(old['allies']),visible_foe_count=len(old['visible_enemies']),elapsed_decisions=finish-j,
               ally_hp4_delta=round(total(cs['allies'])-total(bs['allies']),2),
               allies_alive4_delta=len(cs['allies'])-len(bs['allies']),
               enemy_hp4_delta=round(total(cs['visible_enemies'])-total(bs['visible_enemies']),2) if len(cs['visible_enemies'])==5 and len(bs['visible_enemies'])==5 else None)
    return out
if __name__=='__main__':
    s,*arms=sys.argv[1:]
    for a in arms:
        m=json.load(open(HERE/'manifests'/f'{s}.json'));rows=[calc(s,a,i) for i in range(1,len(m['episodes'])+1)]
        rows=[r for r in rows if r]
        d={'n':len(rows),'changed':sum('step' in r for r in rows),'pairs':rows}
        (HERE/'reports').mkdir(exist_ok=True)
        (HERE/'reports'/f'{s}_{a}_windows.json').write_text(json.dumps(d,separators=(',',':')))
        print(a,d['n'],d['changed'])
