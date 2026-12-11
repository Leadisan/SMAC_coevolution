"""Select an optional strategy only on matched development prefixes with low incumbent value."""
from pathlib import Path
from collections import Counter
import json,math,random
from summary import rows,gettrace,features,P
from outcome_features import State
RISK_ARMS=['crossfire','role_trial','medical_risk','lure','tempo','field_full','relay']
CUTS=[.55,.68,.77,.84,.9,.94,.97,.99,1.01]
def score(models,z):
    probs=[]
    for m in models.values():
        v=m['bias']+sum(w*(x-c)/u for w,x,c,u in zip(m['slope'],z,m['center'],m['scale']));probs.append(1/(1+math.exp(-max(-60,min(60,v)))))
    return sum(probs)/len(probs)
def collect():
    model=json.loads((P/'outcome_model.json').read_text());data={}
    for arm in RISK_ARMS:
        cases=[]
        for st in ['R1','R2']:
            candidates=rows(st,arm);orig=rows(st,'champ');medbase=rows(st,'fire_trial' if st=='R1' else 'support_shot')
            for i,r in candidates.items():
                if i not in orig or i not in medbase:continue
                default=gettrace(st,'champ',i)
                if not features(default[0])['med']:continue
                base_name='fire_trial' if st=='R1' else 'support_shot'
                old=gettrace(st,base_name,i);new=gettrace(st,arm,i);state=State()
                for j,(x,y) in enumerate(zip(old,new)):
                    assert x['allies']==y['allies'] and x['enemies']==y['enemies'] and x['masks']==y['masks']
                    z=state.update(x['allies'],x['enemies'])
                    if x['actions']!=y['actions']:
                        p=score(model['models'],z);g=int(r['outcome']=='win')-int(medbase[i]['outcome']=='win')
                        cases.append(dict(seed=r['seed'],stage=st,scene=i,step=j+1,prob=p,gain=g));break
        data[arm]=cases
    return model,data
def main():
    model,data=collect();nn=sorted(set(v['seed'] for arr in data.values() for v in arr));policies={}
    grid=[]
    for arm,rs in data.items():
        for cut in CUTS:
            sub=[v for v in rs if v['prob']<=cut]
            if len(sub)<3:continue
            grid.append((arm,cut,sub))
    for seed in model['train_seeds']:
        rng=random.Random(seed);weights=Counter(rng.choices(nn,k=len(nn)));champ=(-1e-8,None,0)
        for arm,cut,sub in grid:
            n=sum(weights[r['seed']] for r in sub);gp=sum(weights[r['seed']] for r in sub if r['gain']==1);gn=sum(weights[r['seed']] for r in sub if r['gain']==-1)
            if n<5 or gp<=gn:continue
            value=gp-1.3*gn-.22*math.sqrt(gp+gn)-.010*n
            if value>champ[0]:champ=(value,arm,cut)
        policies[str(seed)]={'arm':champ[1],'cut':champ[2]}
    (P/'risk_gate_fit.json').write_text(json.dumps(dict(training=policies,data=data,default_fitness_model='A',stage_filter=['R1','R2']),indent=2))
    print(policies)
    for arm in RISK_ARMS:
        print(arm,[(round(cut,2),sum(r['gain']==1 for r in rs),sum(r['gain']==-1 for r in rs),len(rs)) for a,cut,rs in grid if a==arm and cut in [.77,.9,.97,1.01]])
if __name__=='__main__':main()
