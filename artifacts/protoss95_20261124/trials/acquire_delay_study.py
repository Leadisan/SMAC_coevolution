from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import Counter
from pathlib import Path
import json,time
import run
from compare import native,HERE

def main():
    name='acquire_delay_cover'
    sources={}
    for a in ('acquire_cover','shot_history_safe'):
        p=run.n.arm_path(a);sources.update(run.n.read(p)['sources']);sources.update(run.n.frozen(p))
    for p in (HERE/'acquire_delay.py',HERE/'decision.py'):sources.update(run.n.frozen(p))
    run.n.write(run.n.arm_path(name),dict(module=str((HERE/'acquire_delay.py').relative_to(run.ROOT)),variant=name,sources=sources))
    scenes=run.n.read(HERE/'acquire_protocol.json')['selected'];tasks=[(s,name,i) for s,i,_ in scenes]
    for workers in (2,1):
        remain=[j for j in tasks if not(run.n.home(*j)/'complete.json').is_file()]
        if not remain:break
        try:
            with ProcessPoolExecutor(workers) as ex:
                jobs=[ex.submit(run.batch,remain[i:i+6]) for i in range(0,len(remain),6)]
                for f in as_completed(jobs):f.result()
            break
        except Exception:
            if workers==1:raise
    while any(not (run.n.home(s,'acquire_cover',i)/'complete.json').is_file() for s,i,_ in scenes):time.sleep(3)
    result=[];cnt=Counter()
    for s,i,seed in scenes:
        be,b,_=native(s,'shot_history_safe',i);ae,a,_=native(s,'acquire_cover',i);de,d,_=native(s,name,i)
        assert all(x[k]==be[k] for x in (ae,de) for k in ('sc2_seed','scenario_sha256','initial_state_sha256'))
        assert b[0]['actions']==d[0]['actions']
        bound={str(k):v for k,v in enumerate(a[0]['actions']) if b[0]['actions'][k]!=v};assert d[0]['tactic']['bound']==bound
        w=[x['outcome']=='win' for x in (be,ae,de)]
        changed_first=b[0]['actions']!=a[0]['actions'];changed_delayed=b[1]['actions']!=d[1]['actions']
        cnt.update(dict(n=1,base=int(w[0]),immediate=int(w[1]),delayed=int(w[2]),intended=int(changed_first),actually_changed_after_delay=int(changed_delayed),immediate_over_delayed=int(w[1] and not w[2]),delayed_over_immediate=int(w[2] and not w[1])))
        result.append(dict(seed=seed,panel=s,i=i,base=be['outcome'],immediate=ae['outcome'],delay=de['outcome'],bound=bound,delay_actual=changed_delayed))
    (HERE/'reports/acquire_timing.json').write_text(json.dumps(dict(totals=cnt,rows=result),indent=1));print(cnt)
if __name__=='__main__':main()
