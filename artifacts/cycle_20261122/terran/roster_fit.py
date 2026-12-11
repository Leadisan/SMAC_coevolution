"""Train a small treatment selector using paired full-game results and whole-episode bootstrap seeds."""
import json,random,statistics
from collections import Counter
from summary import P,features,rows,gettrace
from run import arm_lock
from switch_fit import SEEDS
ARMS=['champ','fire_trial','glm_now','crossfire','fire_profit','fire_trade','medical_risk','role_trial','relay','fire_once','lure','lure_one','relay_early']
def gather(limit):
    b=rows('R1','champ');rr={a:rows('R1',a) for a in ARMS}
    data=[]
    for i in range(1,limit+1):
        op=features(gettrace('R1','champ',i)[0])
        if op['med']==0:continue
        assert all(i in rs for rs in rr.values()),i
        data.append((i,op,{a:int(ra[i]['outcome']=='win') for a,ra in rr.items()}))
    return data
def fit(data,seed):
    rng=random.Random(seed); weights=Counter(rng.choices([i for i,_,w in data],k=len(data)))
    def best(v):
        def calc(a):
            plus=sum(weights[i] for i,_,w in v if w[a]>w['champ']);minus=sum(weights[i] for i,_,w in v if w[a]<w['champ'])
            return plus-1.25*minus-(.45 if a!='champ' else 0),-ARMS.index(a)
        arm=max(ARMS,key=calc);return calc(arm)[0],arm
    root,br=best(data);rules=dict(default=br)
    for dim,test,cut in [('spread',lambda f:f['spread'],.5),('med',lambda f:f['med']>1,1),('marauders',lambda f:f['marauders']>=3,2)]:
        low=[r for r in data if not test(r[1])];hi=[r for r in data if test(r[1])]
        if min(len(low),len(hi))<8:continue
        sl,al=best(low);sr,ar=best(hi)
        if sl+sr>root+2.0 and al!=ar:
            root=sl+sr-2.0;rules=dict(feature=dim,cut=cut,left=al,right=ar)
    return rules
def infer(r,f):
    if 'default' in r:return r['default']
    return r['left'] if f[r['feature']]<=r['cut'] else r['right']
def choose(models,f,arms=ARMS):
    if f['med']==0:return 'champ'
    votes=Counter(infer(t,f) for t in models.values());return max(arms,key=lambda a:(votes[a],-arms.index(a)))
def main(name,limit):
    data=gather(limit);models={str(seed):fit(data,seed) for seed in SEEDS}
    rwin=sum(w[choose(models,f)] for i,f,w in data);base=sum(w['champ'] for _,f,w in data)
    extra=['roster_live.py',*[a+'.py' for a in ARMS if a!='champ'],'fire_trial.py','fire_profit.py','relay.py','lure.py']
    spec=dict(arms=ARMS,training_seeds=SEEDS,trees=models,include=sorted(set(extra)),train=[rwin,base,len(data)],training_index_max=limit,per_seed={k:sum(w[choose({k:r},f)] for _,f,w in data) for k,r in models.items()})
    dest=P/(name+'.json');assert not dest.exists()
    dest.write_text(json.dumps(spec,indent=2))
    (P/(name+'.py')).write_text('from roster_live import Roster\nclass TeamPolicy(Roster):\n    def __init__(self):\n        super().__init__('+repr(name)+')\n');arm_lock(name)
    print(spec['train'],models,spec['per_seed'])
if __name__=='__main__':
    import sys
    main(sys.argv[1],int(sys.argv[2]))
