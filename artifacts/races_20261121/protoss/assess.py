from pathlib import Path
from collections import Counter,defaultdict
from math import comb,sqrt
import json,gzip,sys,hashlib
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def game(s,a,i,details=False):
    root=HERE/'games'/s/a/f'{i:03d}'
    if not (root/'completion.json').exists():return
    rc=read(root/'completion.json');p=root/str(rc['attempt']);r=read(p/'result.json');ep=r['episode']
    assert ep['complete'] and ep['balance_audit']['passed']
    if details:
        assert hashlib.sha256((p/'result.json').read_bytes()).hexdigest()==rc['sha']
        assert hashlib.sha256((p/'trace.jsonl.gz').read_bytes()).hexdigest()==r['trace_sha']
        assert hashlib.sha256((p/'episode.SC2Replay').read_bytes()).hexdigest()==ep['replay_sha256']
        return ep,[json.loads(t) for t in gzip.open(p/'trace.jsonl.gz','rt')]
    return ep
def summary(s,a,details=False):
    m=read(HERE/'manifests'/f'{s}.json');cases=[]
    for i in range(1,len(m['episodes'])+1):
        cb=game(s,a,i,details);b=game(s,'four_unit',i,details)
        if cb is None or b is None:continue
        if details:
            cb,trace=cb;b,baseline=b
            diff=None
            for x,y in zip(trace,baseline):
                assert all(x[k]==y[k] for k in ['before','masks','p0','allies','visible_enemies'])
                if x['actions']!=y['actions']:diff=x['step'];break
            if diff is None:assert len(trace)==len(baseline) and cb['outcome']==b['outcome']
            first=trace[0]; stats=Counter(z[0] for z in first['allies'].values());extra={'colossus':stats[4],'stalker':stats[74],'initial_compact':max((sum((x-y)**2 for x,y in zip(u[1],v[1])) for u in first['allies'].values() for v in first['allies'].values()))<=36,'first_diff':diff}
        else:extra={}
        assert all(cb[k]==b[k] for k in ('initial_state_sha256','sc2_seed','scenario_sha256'))
        assert cb['scenario_sha256']==m['episodes'][i-1]['sha256']
        cases.append(dict(i=i,seed=b['sc2_seed'],base=b['outcome'],arm=cb['outcome'],**extra))
    if not cases:return {}
    n=len(cases);b=sum(c['base']=='win' for c in cases);w=sum(c['arm']=='win' for c in cases)
    g=sum(c['base']!='win' and c['arm']=='win' for c in cases);l=sum(c['base']=='win' and c['arm']!='win' for c in cases)
    z=1.959964;rate=w/n;rad=z*sqrt(rate*(1-rate)/n+z*z/(4*n*n));den=1+z*z/n
    out={'n':n,'base_wins':b,'wins':w,'gains':g,'losses':l,'draws':sum(c['arm']=='draw' for c in cases),'winrate':rate,'wilson95':[(rate+z*z/(2*n)+sign*rad)/den for sign in [-1,1]],'p_two':min(1,2*sum(comb(g+l,i) for i in range(min(g,l)+1))/2**(g+l)),'cases':cases}
    if details:out['divergences']=sum(c['first_diff'] is not None for c in cases)
    return out
if __name__=='__main__':
 s=sys.argv[1]
 for a in sys.argv[2:]:
    d=summary(s,a,True)
    (HERE/'reports').mkdir(exist_ok=True)
    (HERE/'reports'/f'{s}_{a}.json').write_text(json.dumps(d,separators=(',',':'))+'\n')
    print(s,a,{k:v for k,v in d.items() if k!='cases'})
