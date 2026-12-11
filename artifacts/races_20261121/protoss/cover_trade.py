"""Four-step team return and protected unit economics with replay-audited fog coverage."""
from cover_replay import timeline
from assess import HERE
from experiment import native
from collections import Counter
import json

def measure(rows,start,end,actor,events):
    r=rows[end];et_alive=5-sum(e['owner']==2 and e['step']<r['step'] for e in events);actual=5-sum(e['owner']==1 and e['step']<r['step'] for e in events);assert actual==len(r['allies'])
    def total(dictionary):return sum(u[2]+u[3] for u in dictionary.values())
    team=picked=0
    for x,y in zip(rows[start:end],rows[start+1:end+1]):
        for a,u in x['allies'].items():
            if a not in y['allies']:continue
            released=y['allies'][a][4] > max(0.,u[4]-8)+.5
            team+=released;picked+=int(released and a==actor)
    u=r['allies'].get(actor);return {'ally_hp':total(r['allies']),'actor_hp':(u[2]+u[3]) if u else 0.,'allies':actual,'actor_alive':u is not None,'enemies':et_alive,'enemy_hp':total(r['visible_enemies']) if et_alive==len(r['visible_enemies']) else None,'shots':team,'actor_shots':picked}

def go():
 source=native.read(HERE/'reports/cover_before_deficit.json');data={}
 for s,events in source.items():
    out=[]
    for r in events:
        i=r['scene'];b,bt,be,_=timeline(s,'four_unit',i);c,ct,ce,_=timeline(s,'tether',i);start=r['step']-1;end=min(start+4,len(ct)-1,len(bt)-1)
        old=measure(bt,start,end,r['actor'],be);new=measure(ct,start,end,r['actor'],ce);
        change={k:(new[k]-old[k]) if old[k] is not None and new[k] is not None else None for k in old}
        out.append(dict(scene=i,seed=r['seed'],step=r['step'],length=end-start,actor=r['actor'],base=r['base'],candidate=r['tether'],original=old,revised=new,change=change))
    data[s]=out
 (HERE/'reports'/'cover_exchange_windows.json').write_text(json.dumps(data,indent=1)+'\n')
 for s,out in data.items():
    print(s,len(out),'allied hp total',round(sum(i['change']['ally_hp'] for i in out),1),'actor hp',round(sum(i['change']['actor_hp'] for i in out),1),'individual shots',sum(i['change']['actor_shots'] for i in out),'team shots',sum(i['change']['shots'] for i in out),'visible',sum(i['change']['enemy_hp'] is not None for i in out))
if __name__=='__main__':go()
