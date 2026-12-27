"""Describe local consequences after first verified D divergence in P10. No model selection."""
import os,sys,csv,collections
sys.path.insert(0,os.environ['F'])
from core import *
dest=Path(os.environ['U'])/'cases'
rows=[]
for s in SEEDS:
    folder=Z/'held'/str(s)
    eps=[];b=[]
    for arm in ['BB','only_old']:
        j=read(folder/(arm+'.json'));f=folder/(arm+'.npz')
        assert j['state']==sha(f)
        with np.load(f)as v:b.append({k:v[k]for k in v})
        eps.append(j['episodes'])
    def first(a):
        p=np.flatnonzero(a)
        return int(p[0])if len(p)else -1
    def movement(act):return 2<=act<=5
    for i,(x,y)in enumerate(zip(*eps)):
        assert x['initial_state_hash']==y['initial_state_hash']
        p,r=[{h:f[h][f['ep']==i]for h in ['o','av','act']}for f in b]
        n=min(len(p['act']),len(r['act']))
        t=first((p['act'][:n]!=r['act'][:n]).any(1))
        end=t+1 if t>=0 else n
        paired=all(np.array_equal(p[h][:end],r[h][:end])for h in ['o','av'])
        ag=[] if t<0 else np.flatnonzero(p['act'][t]!=r['act'][t]).tolist()
        pred=read(path(s)/'B.plan.json')['invent'][0]['name']
        label='same'if t<0 else 'other';after=before=align=None
        if paired and len(ag)==1:
            k=ag[0];a,c=[int(q['act'][t,k])for q in [p,r]]
            if movement(a)and movement(c) and not p['av'][t,k,6:].any() and k!=x['slot']:
                label='rear_move'
                def next_attack(q):return first(q['av'][t:,k,6:].any(-1))
                after,before=[next_attack(q) for q in [p,r]]
                if min(after,before)<0:label+='_censored'
                elif after==before:label+='_same'
                else:label+='_late'if after>before else '_early'
                E=p['o'][t,k,4:49].reshape(5,9)
                if E[:,4].max()>0:
                    e=E[np.where(E[:,4]>0,E[:,1],10).argmin(),2:4]
                    u=np.asarray([[0,1],[0,-1],[1,0],[-1,0]])
                    align=float((u[a-2]-u[c-2])@e)
        rows.append(dict(seed=s,layout=IDFIRST+i,new=pred,win=x['win'],old=y['win'],delta=x['win']-y['win'],
            verified=paired,slot=x['slot'],first=t,agents=ag,group=label,legalNew=after,legalOld=before,align=align))
with (dest/'all10.csv').open('w',encoding='utf-8-sig')as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for subset in [rows,[r for r in rows if r['seed']==31103]]:
    print(len(subset),'unverified',sum(not r['verified']for r in subset))
    for g in sorted(set(r['group']for r in subset)):
        a=[r for r in subset if r['group']==g]
        print(g,len(a),collections.Counter(r['delta']for r in a))
