"""One common predeclared development cohort, two public timing rules crossed with two executors."""
from audit import *
from formal import rate_ci
import random
ARMS=['relay_pulse','relay_hold','timed_pulse','timed_hold']
def measure(complete=False):
    rows=[];panel={}
    for s in ('learn','check','fresh'):
        m=native.read(native.manifest(s));panel[s]={'eligible':0,'paired':0}
        for i,e in enumerate(m['episodes'],1):
            ec=e['episode_config'];t=ec['team_gen']['ally_team'];p=ec['ally_start_positions']['item']
            if 'colossus' in t or t.count('stalker')<4 or max(math.dist(x,y) for x in p for y in p)<=6:continue
            panel[s]['eligible']+=1
            arms={a:fetch(s,a,i,complete) for a in ARMS}
            if not all(arms.values()):continue
            if complete:arms={a:pair[0] for a,pair in arms.items()}
            assert len({r['initial_state_sha256'] for r in arms.values()})==1 and all(r['scenario_sha256']==e['sha256'] for r in arms.values())
            panel[s]['paired']+=1;rows.append(dict(s=s,i=i,seed=e['sc2_seed'],outcomes={a:r['outcome'] for a,r in arms.items()}))
    result={}
    def calc(rs):
        out={};n=len(rs)
        if not n:return {}
        vs=lambda a:[int(r['outcomes'][a]=='win') for r in rs]
        for a in ARMS:out[a]=sum(vs(a))
        for b,a in [('relay_pulse','relay_hold'),('timed_pulse','timed_hold'),('relay_pulse','timed_pulse'),('relay_hold','timed_hold')]:
            contrasts=[x-y for x,y in zip(vs(a),vs(b))];out[f'{a}_vs_{b}']={'gains':contrasts.count(1),'losses':contrasts.count(-1),'net':sum(contrasts)}
        dd=[(a-b)-(c-d) for a,b,c,d in zip(vs('timed_hold'),vs('timed_pulse'),vs('relay_hold'),vs('relay_pulse'))];rng=random.Random(222);boot=sorted(sum(rng.choices(dd,k=n))*100/n for _ in range(5000))
        out['difference_of_differences_points']=sum(dd)*100/n;out['game_bootstrap95']=[boot[125],boot[4874]];return out
    for s in panel:result[s]=calc([r for r in rows if r['s']==s])
    out=dict(panels=panel,metrics=result,pooled=calc(rows),pairs=rows,interpretation='Difference of effects of sustained versus pulse execution using new versus original timing; native paired game win indicators. Each arm independent full rerun, new timing only changes startup; effect estimates apply to dispersed teams with >=4 Stalkers and no Colossus.')
    if complete:
        assert all(z['eligible']==z['paired'] for z in panel.values());native.write(HERE/'reports'/'timing_executor_factorial.json',out)
    return out
if __name__=='__main__':
 r=measure('release' in sys.argv);print(r['panels'],r['pooled'])
