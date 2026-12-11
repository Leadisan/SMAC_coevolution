"""Realized own displacement, next legal hit and cooldown resets after a reroute."""
from collections import Counter
import math,sys,json
from assess import game,HERE

def result(s,a,i):
    x=game(s,'four_unit',i,True);y=game(s,a,i,True)
    if x is None or y is None:return
    bx,bt=x;cy,ct=y
    rec={'seed':bx['sc2_seed'],'base':bx['outcome'],'candidate':cy['outcome']}
    for j,(b,c) in enumerate(zip(bt,ct)):
        if b['actions']!=c['actions']:break
    else:return rec
    assert b['before']==c['before']
    ids=[n for n in b['allies'] if b['actions'][int(n[1:])]!=c['actions'][int(n[1:])]]
    k=min(j+4,len(bt)-1,len(ct)-1)
    def measure(t):
        rows=t[j:k+1];hops=[]
        for n in ids:
            moved=next((math.dist(r['allies'][n][1],rows[0]['allies'][n][1]) for r in rows[1:2] if n in r['allies']),None)
            first=None;fire=0
            for h,(l,r) in enumerate(zip(rows,rows[1:]),1):
                if n not in l['allies'] or n not in r['allies']:continue
                if r['allies'][n][4]>max(0,l['allies'][n][4]-8)+.5:
                    fire+=1
                    if first is None:first=h
            legal=next((r['step']-rows[0]['step'] for r in rows if n in r['allies'] and any(r['masks'][int(n[1:])][6:])),None)
            hops.append(dict(actor=n,step_distance=moved,first_fire=first,releases=fire,legal=legal))
        return hops
    rec.update(step=j+1,actors=ids,original=measure(bt),revised=measure(ct))
    return rec
if __name__=='__main__':
 s,*arms=sys.argv[1:]
 for a in arms:
    n=len(json.load(open(HERE/f'manifests/{s}.json'))['episodes']);cases=[r for i in range(1,n+1) if (r:=result(s,a,i))]
    changed=[r for r in cases if 'actors' in r];summ={}
    for arm in ['original','revised']:
        ac=[v for r in changed for v in r[arm]]
        summ[arm]=dict(real_actors=len(ac),moved_nearly_one=sum((v['step_distance'] or 0)>.6 for v in ac),deployed_legal=sum(v['legal'] is not None for v in ac),released=sum(v['releases'] for v in ac),released_by_four=sum(v['first_fire'] is not None for v in ac))
    out=dict(total=len(cases),changed=len(changed),first_four=summ,cases=cases)
    (HERE/'reports'/f'{s}_{a}_credit.json').write_text(json.dumps(out,separators=(',',':')))
    print(a,len(cases),len(changed),summ)
