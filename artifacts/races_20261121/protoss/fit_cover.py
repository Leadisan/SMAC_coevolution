from assess import HERE,game
from experiment import native
from cover_features import features
from handoff_features import accept
from fit_handoff import score
import math
SPEC={'threats':[2,3],'available_support':[1,2],'health_fraction':[.4,.65,.85],'recent_loss':[15,29],'front_giant':[.5],'front_ranged':[.5],'giants':[0,1],'edge_distance':[4.,8.],'nearest_ally':[2.5,5.],'members':[3,4],'own_cd':[8.],'gap':[0.,1.3],'visible':[2,4]}
def gather(s):
    rows=[];man=native.read(native.manifest(s))
    for i,ep in enumerate(man['episodes'],1):
        er=game(s,'tether',i,True);br=game(s,'four_unit',i,True)
        if not er or not br:raise RuntimeError(('missing',s,i))
        c,tt=er;b,bt=br;prev={};f=None
        for x,y in zip(tt,bt):
            assert x['before']==y['before']
            if x['actions']!=y['actions']:
                js=[j for j in range(5) if x['actions'][j]!=y['actions'][j]];assert len(js)==1;j=js[0]
                f=features(y,prev,'u'+str(j),y['actions'][j],x['actions'][j]);break
            prev=y['allies']
        if f is None:assert len(tt)==len(bt) and c['outcome']==b['outcome']
        rows.append(dict(scene=i,features=f,base=b['outcome'],branch=c['outcome']))
    return rows
if __name__=='__main__':
 data={s:gather(s) for s in ('D','V')};rules=[True]+[{'feature':f,'threshold':v,'le':le} for f,vs in SPEC.items() for v in vs for le in (True,False)]; opts=[]
 for rule in rules:
    stats=[score(data[s],rule) for s in ('D','V')];q=sum(d['gains']+d['losses'] for d in stats);net=sum(d['net'] for d in stats)
    if min(d['active'] for d in stats)<8 or min(d['net'] for d in stats)<0:continue
    value=net-math.sqrt(q)-.85*(rule is not True)
    opts.append((value,min(d['net'] for d in stats),sum(d['active'] for d in stats),rule,stats))
 best=max(opts,key=lambda x:x[:3]) if opts else None
 chosen={'arm':'tether','rule':best[3],'stats':best[4],'score':best[0]} if best and best[0]>0 else {'arm':None,'rule':False}
 native.write(HERE/'cover_model.json',dict(selection=chosen,full=score(data['D']+data['V'],True),features=SPEC,rows=data,method='First real four_unit/tether divergence only. Data only from native outcomes. Conditional full-controller release, follows actual chosen full trajectory. Require nonnegative net and at least eight eligible in both D/V.'))
 print(chosen)
