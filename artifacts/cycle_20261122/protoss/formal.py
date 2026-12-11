"""Freeze exactly one candidate, run three independent natural-start panels, audit all native pairs."""
from audit import *
from collections import Counter
import random

def freeze(arm,reason,ss):
    a=native.read(native.arm_path(arm));native.verify(a['sources']);source={f:native.sha(HERE/f) for f in ('study.py','audit.py','formal.py')};source.update(native.frozen(Path(native.__file__)));stamp=native.utc()
    for s in ss:
        p=HERE/f'freeze_{s}.json'
        if p.exists():assert native.read(p)['arm']==arm;continue
        native.write(p,dict(arm=arm,arm_sha=native.sha(native.arm_path(arm)),baseline=BASE,baseline_sha=native.sha(native.arm_path(BASE)),manifest=native.sha(native.manifest(s)),technical_sources=source,time=stamp,decision=reason,metric='wins/all 100 native matches per stratum. Paired signs, 95% Wilson and 95% resample by complete games. No tuning on formal outcomes.'))

def rate_ci(w,n):
 z=1.959963985;p=w/n;den=1+z*z/n;mid=p+z*z/(2*n);d=z*((p*(1-p)/n+z*z/(4*n*n))**.5);return [(mid-d)/den,(mid+d)/den]

def aggregate(rows):
    n=len(rows);w=sum(r['candidate']=='win' for r in rows);b=sum(r['base']=='win' for r in rows);d=[int(r['candidate']=='win')-int(r['base']=='win') for r in rows];g=d.count(1);l=d.count(-1);rng=random.Random(6632);boot=sorted(sum(rng.choices(d,k=n))/n for _ in range(10000));
    return dict(n=n,new=w,old=b,draws=sum(r['candidate']=='draw' for r in rows),old_draws=sum(r['base']=='draw' for r in rows),gains=g,losses=l,win_rate=w/n,wilson95=rate_ci(w,n),net_points=100*(w-b)/n,paired_bootstrap95_points=[100*boot[250],100*boot[9749]],paired_p=min(1.,2*sum(comb(g+l,k) for k in range(min(g,l)+1))/(2**(g+l))))

def release(ss):
    from subprocess import check_output
    final={};rows=[];seeds=set();hashes=set();initial=set();files={};counts={}
    for s in ss:
        lock=native.read(HERE/f'freeze_{s}.json');a=lock['arm'];assert lock['manifest']==native.sha(native.manifest(s));assert lock['arm_sha']==native.sha(native.arm_path(a));assert lock['baseline_sha']==native.sha(native.arm_path(BASE));
        for f,h in lock['technical_sources'].items():assert h==native.sha(HERE/f if (HERE/f).exists() else ROOT/f)
        r=compare(s,a,BASE,True);assert r['n']==100;r['summary']=aggregate(r['cases']);final[s]=r;rows.extend(r['cases']);episodes=native.read(native.manifest(s))['episodes'];before=set();counts[s]={}
        for arm in (BASE,a):
            l=native.read(native.arm_path(arm));native.verify(l['sources']);nn=0;steps=0;outcomes=Counter()
            for i,ep in enumerate(episodes,1):
                home=native.home(s,arm,i);rc=native.read(home/'completion.json');result=native.read(home/str(rc['attempt'])/'result.json');e=result['episode'];assert result['arm_sha']==native.sha(native.arm_path(arm)) and result['manifest_sha']==lock['manifest'] and e['scenario_sha256']==ep['sha256'] and e['sc2_seed']==ep['sc2_seed'];nn+=1;steps+=e['steps'];outcomes[e['outcome']]+=1
                if arm==a:assert e['initial_state_sha256'] not in initial;initial.add(e['initial_state_sha256'])
            counts[s][arm]={'verified':nn,'decisions':steps,'outcomes':outcomes}
        for ep in episodes:assert ep['sc2_seed'] not in seeds and ep['sha256'] not in hashes;seeds.add(ep['sc2_seed']);hashes.add(ep['sha256'])
    pool=aggregate(rows);out=dict(frozen=lock['arm'],per_seed={s:r['summary'] for s,r in final.items()},pooled=pool,complete_initial_states=len(initial),receipt_checks=counts);native.write(HERE/'reports'/f'{ss[0]}_formal.json',out)
    for s,r in final.items():native.write(HERE/'reports'/f'{s}_formal_pairs.json',r)
    print(out)
if __name__=='__main__':
 op,*args=sys.argv[1:]
 if op=='freeze':freeze(args[0],args[1],args[2].split(','))
 elif op=='run':
    ss=args[0].split(',');jobs=[(s,native.read(HERE/f'freeze_{s}.json')['arm'],i) for i in range(1,101) for s in ss];run(jobs,int(args[1]))
 elif op=='release':release(args[0].split(','))
