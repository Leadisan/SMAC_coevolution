"""Check a complete frozen matched panel and report uncertainty by independent game."""
from analyze import *
import hashlib,itertools,random,collections
from math import comb,sqrt
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def wilson(h,n):
    z=1.95996398454
    mu=(h+z*z/2)/(n+z*z);width=z*sqrt(h*(n-h)/n+z*z/4)/(n+z*z)
    return [mu-width,mu+width]
def paired_changes(table):
    gain=sum(a!=1 and b==1 for a,b in table);loss=sum(a==1 and b!=1 for a,b in table);n=len(table);d=gain+loss
    p=min(1.,2*sum(comb(d,i) for i in range(min(gain,loss)+1))/2**d)
    rng=random.Random(3701);diffs=sorted(sum(b-a for a,b in rng.choices(table,k=n))/n for _ in range(10000))
    return dict(n=n,before=sum(a for a,b in table),after=sum(b for a,b in table),gain=gain,loss=loss,p_two_sided=p,delta=(gain-loss)/n,paired_bootstrap_interval=[diffs[249],diffs[9750]],win_interval=wilson(sum(b for a,b in table),n))
def measure(s,a,b):
    sets=[get(s,name) for name in (a,b)]
    seeddata=read(HERE/(s+'.json'))['episodes'];n=len(seeddata)
    assert all(set(v)==set(range(n)) for v in sets)
    groups=collections.defaultdict(list);outs=Counter();firsts=[];same=0;before_different=0;hard=[];active=Counter()
    for i in range(n):
        pair=[v[i] for v in sets]; ts=[]
        for arm,r in zip((a,b),pair):
            p=HERE/'games'/s/arm/f'{i:03d}'
            assert digest(p/'episode.SC2Replay')==r['replay'] and digest(p/'trace.gz')==r['trace']
            assert r['seed']==seeddata[i]['sc2_seed'] and r['scenario']==seeddata[i]['sha256']
            t=trace(s,arm,i);assert len(t)==r['steps'];ts.append(t)
        assert pair[0]['initial']==pair[1]['initial']
        x,y=ts;assert x[0][1:3]==y[0][1:3]
        first=None
        for r,q in zip(x,y):
            if r[1:3]!=q[1:3]:before_different+=1;break
            if r[3]!=q[3]:first=r[0];break
        if first is not None:firsts.append(first)
        elif len(x)==len(y) and pair[0]['outcome']==pair[1]['outcome']:same+=1
        c=init(x);v=tuple(int(r['outcome']=='win') for r in pair)
        for grp in ('all','compact' if c['compact'] else 'spread','bane' if c['bane'] else 'without_bane','hydras_'+str(c['hydra'])):groups[grp].append(v)
        outs[(pair[0]['outcome'],pair[1]['outcome'])]+=1
        active.update(set(len(r[1]) for r in y))
        if len(hard)<6 and v[0]>v[1]:hard.append(pair[0]['seed'])
    out=dict(split=s,reference=a,candidate=b,scenario_count=n,reference_win_loss_draw_vs_candidate={str(k):v for k,v in outs.items()},strata={k:paired_changes(v) for k,v in groups.items()},common_public_prefix_and_action_diverges=len(firsts),identical_action_and_outcome=same,first_state_different_before_actions=before_different,median_first_divergence=sorted(firsts)[len(firsts)//2] if firsts else None,candidate_games_reaching_survivor_counts=dict(active),examples_negative_flip=hard)
    dest=HERE/f'audit_{s}_{b}_vs_{a}.json';dest.write_text(json.dumps(out,indent=2));print(out['strata']['all'],out['first_state_different_before_actions'])
if __name__=='__main__':measure(*sys.argv[1:])
