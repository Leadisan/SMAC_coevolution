"""Replay-level and received observation checks for Terran paired panels."""
import collections,hashlib,json,gzip,math,sys,random
from summary import P,rows,gettrace,features
from math import comb
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(s,a,i,m):
    f=P/'games'/s/a/f'{i:03}';r=json.load(open(f/'result.json'));assert r['seed']==m['sc2_seed'] and r['scenario']==m['sha256']
    assert r['replay_sha']==sha(f/'episode.SC2Replay') and r['trace_sha']==sha(f/'trace.json.gz')
    ts=gettrace(s,a,i);assert len(ts)==r['steps'];assert all(all(mask[ac] for mask,ac in zip(t['masks'],t['actions'])) for t in ts)
    return r,ts
def compare(s,arm,base='base',subset=None):
    manifest=json.load(open(P/'panels'/f'{s}.json'))['episodes'];ids=list(range(1,len(manifest)+1)) if subset is None else subset
    rec=[];stats=collections.defaultdict(collections.Counter)
    for i in ids:
        c,x=verify(s,base,i,manifest[i-1]);d,y=verify(s,arm,i,manifest[i-1]); assert c['initial']==d['initial']
        diff=None
        for l,r in zip(x,y):
            assert l['allies']==r['allies'] and l['enemies']==r['enemies'] and l['masks']==r['masks'],(s,arm,i,l['step'])
            if l['actions']!=r['actions']:diff=l['step'];break
        if diff is None:assert c['outcome']==d['outcome'] and len(x)==len(y)
        w=int(d['outcome']=='win')-int(c['outcome']=='win'); cf=features(x[0]);fac=('spread' if cf['spread'] else 'compact')+('_med' if cf['med'] else '_no_med')
        for key in ('all',fac):
            n=stats[key];n['n']+=1;n['base_wins']+=c['outcome']=='win';n['new_wins']+=d['outcome']=='win';n['gain']+=w==1;n['lost']+=w==-1;n['changed']+=bool(diff);n['new_draw_timeout']+=d['outcome'] in ('draw','timeout')
        rec.append(dict(scene=i,seed=d['seed'],before=c['outcome'],after=d['outcome'],diff=diff,opening=fac,steps=[c['steps'],d['steps']]))
    for n in stats.values():
        a=n['gain'];b=n['lost'];n['exact_p']=min(1,2*sum(comb(a+b,k) for k in range(min(a,b)+1))/2**(a+b));N=n['n'];q=n['new_wins']/N;z=1.96;v=1+z*z/N
        n['win_rate']=q;n['wilson95']=[(q+z*z/(2*N)+d*z*math.sqrt(q*(1-q)/N+z*z/(4*N*N)))/v for d in [-1,1]]
    data=dict(stage=s,variant=arm,comparator=base,stats=stats,episodes=rec)
    (P/f'{s}_{arm}_vs_{base}.json').write_text(json.dumps(data,indent=2));return data
if __name__=='__main__':
 s,a,b=sys.argv[1:4];n=int(sys.argv[4]);v=compare(s,a,b,list(range(1,n+1)));print(v['stats']['all'])
