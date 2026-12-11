"""Fit bootstrap choices on scenario-level matched wins and local health exchange. Never opens any formal stage."""
from summary import P,rows,gettrace,features as opening
from switch_features import features,prediction
from terminal_effects import window
from collections import Counter
import sys,math,random,json,statistics
ARMS=['fire_trial','budget_trial','pair_trial','role_trial','fireline','relay','relay_early','medical_risk','crossfire','lure','lure_one','solo_hold','pair_only','fire_once','glm_now','glm_later','fire_profit','fire_trade']
SEEDS=[13921,24029,35051]
LIMITS={'med':[0,1],'guns':[1,2,3],'marauder':[0,1,2,3],'foes':[1,2,3],'spread':[.5],'step':[7,16,28,42],'count':[1],'kind':[49,52],'hp':[.50,.75,.95],'cd':[4,8,12],'old_group':[0,1],'new_group':[0,1],'range':[0,1,2],'threat':[0,1,2],'nearest':[4,6.1,7.2,9],'cheap':[12,28,50,95],'nearest_medic':[3.7,6,10],'guns_in_contact':[1,2,3],'allies_weak':[0,1]}
def sample(st):
    assert st in ['R1','R2','R3']
    base=rows(st,'champ');record={}
    for arm in ARMS:
        records=[]
        for i,r in sorted(rows(st,arm).items()):
            b=base[i];assert r['initial']==b['initial'];t=gettrace(st,'champ',i);u=gettrace(st,arm,i);j=None
            for k,(before,after) in enumerate(zip(t,u)):
                assert before['allies']==after['allies'] and before['enemies']==after['enemies'] and before['masks']==after['masks']
                if before['actions']!=after['actions']:j=k;break
            if j is None:
                assert b['outcome']==r['outcome'] and len(t)==len(u)
                records.append(dict(scene=i,seed=r['seed'],change=False));continue
            sw=int(r['outcome']=='win')-int(b['outcome']=='win')
            f=features(t[j]['allies'],t[j]['enemies'],t[j]['actions'],u[j]['actions'],t[j]['step'],opening(t[0])['spread'])
            old,new=window(t,j+1),window(u,j+1)
            def exchange(q):return q['visible_enemy_loss']-q['own_loss']
            local=max(-1,min(1,(exchange(new)-exchange(old))/75))
            records.append(dict(scene=i,seed=r['seed'],change=True,j=j,feature=f,winning=sw,local=round(local,4),old_outcome=b['outcome'],new_outcome=r['outcome'],old_window=old,new_window=new))
        record[arm]=records
    return record
def fit(tree_records,weights,depth=2):
    indices=[r for r in tree_records if weights.get(r['seed'],0)]
    def aggregate(xs):
        n=sum(weights[r['seed']] for r in xs);g=sum(weights[r['seed']] for r in xs if r['winning']>0);l=sum(weights[r['seed']] for r in xs if r['winning']<0)
        micro=sum(weights[r['seed']]*r['local'] for r in xs)
        unique={r['seed'] for r in xs};rescued={r['seed'] for r in xs if r['winning']>0}
        score=g-l+.16*micro-1.25-.34*math.sqrt(g+l)
        vote=score/n if n and len(unique)>=5 and len(rescued)>=1 and g>l and score>0 else 0
        return dict(n=n,unique=len(unique),gains=g,losses=l,local=round(micro,3),vote=round(vote,6)),max(0,score) if vote else 0
    result,best=aggregate(indices)
    if depth==0 or len(indices)<14:return result,best
    for name,ts in LIMITS.items():
        for t in ts:
            lo=[r for r in indices if r['feature'][name]<=t];hi=[r for r in indices if r['feature'][name]>t]
            if min(len(lo),len(hi))<4:continue
            ls,sl=aggregate(lo);rs,sr=aggregate(hi)
            if max(sl,sr)>0 and sl+sr-.95>best:
                best=sl+sr-.95;result=dict(feature=name,threshold=t,left=ls,right=rs,score=round(best,4))
    return result,best
def train(data):
    seeds=sorted({r['seed'] for rr in data.values() for r in rr});all_arms={}
    for random_seed in SEEDS:
        rng=random.Random(random_seed);counts=Counter(rng.choices(seeds,k=len(seeds)));models={}
        for a,rr in data.items():
            t,_=fit([r for r in rr if r['change']],counts);models[a]=t
        all_arms[str(random_seed)]=models
    return all_arms
def choose(trees,arm,f):
    v=[prediction(z[arm],f) for z in trees.values()];return statistics.median(v)
def eval_on(data,trees):
    potential={};nset={r['seed'] for rr in data.values() for r in rr}
    for arm,rs in data.items():
        for r in rs:
            if not r['change']:continue
            v=choose(trees,arm,r['feature'])
            if v<=0:continue
            opt=(r['j'],-v,ARMS.index(arm),arm,r['winning'])
            if r['seed'] not in potential or opt<potential[r['seed']]:potential[r['seed']]=opt
    return dict(covered=len(nset),accepted=len(potential),gains=sum(p[-1]==1 for p in potential.values()),lost=sum(p[-1]==-1 for p in potential.values()),selected=dict(Counter(p[-2] for p in potential.values())))
if __name__=='__main__':
    raw=sample('R1');(P/'R1_interventions.json').write_text(json.dumps(raw,indent=2))
    m=train(raw);params={'training_seeds':SEEDS,'trees':m,'arms':ARMS,'required_votes':2,'rule':'At the first positive median decision, switch to that full-mode policy; at most one commitment per game.'}
    (P/'switch_params.json').write_text(json.dumps(params,indent=2))
    print(eval_on(raw,m))
