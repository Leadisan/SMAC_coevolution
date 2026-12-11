from data import *
import sys
from math import comb,sqrt
def wilson(w,n):
 p=w/n;z=1.95996398454;scale=1+z*z/n;c=(p+z*z/(2*n))/scale;v=z*sqrt((p*(1-p)+z*z/(4*n))/n)/scale;return [c-v,c+v]
def summary(q):
 w=sum(y==1 for x,y in q);a=sum(x==1 for x,y in q);g=sum(x==0 and y==1 for x,y in q);l=sum(x==1 and y==0 for x,y in q);tot=g+l;pv=min(1.,2*sum(comb(tot,j) for j in range(min(g,l)+1))/2**tot) if tot else 1.
 return dict(n=len(q),old=a,new=w,old_wilson95=wilson(a,len(q)),new_wilson95=wilson(w,len(q)),gain=g,loss=l,same=len(q)-tot,p_difference_2s=pv,change=(w-a)/len(q))
def audit(split,arm,baseline):
 z0=get(split,baseline);z1=get(split,arm);m=read(D/(split+'.json'));assert len(m['episodes'])==300 and len(z0)==len(z1)==300 and set(z0)==set(z1)==set(range(300))
 paired=[];breakdowns={};scenarios=[];identical=Counter();checks=Counter()
 for i in range(300):
    a,b=z0[i],z1[i];ep=m['episodes'][i];assert a['seed']==b['seed']==ep['sc2_seed'] and a['scenario']==b['scenario']==ep['sha256'] and a['initial']==b['initial'];checks['seed_scenario_initial_match']+=1
    pair=(int(a['outcome']=='win'),int(b['outcome']=='win'));paired.append(pair)
    traces=[]
    for arm0,res in [(baseline,a),(arm,b)]:
        root=D/'games'/split/arm0/f'{i:03d}';assert hashlib.sha256((root/'trace.gz').read_bytes()).hexdigest()==res['trace'] and hashlib.sha256((root/'episode.SC2Replay').read_bytes()).hexdigest()==res['replay'];rows=trace(split,arm0,i);assert res['steps']==len(rows);traces.append(rows);checks['trace_replay_and_steps']+=1
    t0,t1=traces;first=None
    for r,s in zip(t0,t1):
        assert r[1:3]==s[1:3]
        if r[3]!=s[3]:first=r[0];break
    if first is None:assert len(t0)==len(t1) and a['outcome']==b['outcome']
    identical['identical_entire_native_action_trace' if first is None else 'first_action_divergence_state_verified']+=1
    p=t0[0][1];spread=max(math.dist(v[1],u[1]) for v in p.values() for u in p.values())>7.5;has_bane=any(v[0]==9 for v in p.values())
    for key in [f'spread_{spread}',f'bane_{has_bane}']:breakdowns.setdefault(key,[]).append(pair)
    scenarios.append(dict(seed=a['seed'],i=i,control=a['outcome'],candidate=b['outcome'],first_change=first))
 panels=[dict(seed=m['episodes'][offset]['sc2_seed'],**summary(paired[offset:offset+100])) for offset in (0,100,200)]
 return dict(split=split,arm=arm,baseline=baseline,total=summary(paired),panels=panels,passed_80_every_block=all(x['new']>=80 for x in panels),passed_strictly_80_every_block=all(x['new']>80 for x in panels),condition_results={k:summary(v) for k,v in breakdowns.items()},audit=dict(checks=checks,action_prefixes=identical),scenarios=scenarios)
if __name__=='__main__':
 split,arm=sys.argv[1:3];base='forecast';out=audit(split,arm,base);p=D/f'{split}_{arm}_audit.json';p.write_text(json.dumps(out,indent=2));print(out['total'],out['panels'])
