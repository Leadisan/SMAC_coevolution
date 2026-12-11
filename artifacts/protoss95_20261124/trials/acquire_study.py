from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import gzip,json,sys
from decision import BASE,HERE,read
from learn import location,episode
from first_assignment import domain
import run
ARMS=['acquire_once','acquire_pair','acquire_cover']
def main():
    for a in ARMS:
        deps=run.n.read(run.n.arm_path('shot_history_safe'))['sources'].copy()
        for p in (run.n.arm_path('shot_history_safe'),HERE/'first_assignment.py',HERE/'decision.py'):deps.update(run.n.frozen(p))
        run.n.write(run.n.arm_path(a),dict(module=str((HERE/'first_assignment.py').relative_to(run.ROOT)),variant=a,sources=deps))
    cases=[]
    for pref in ('train','trainextra','trainbig'):
        for j in range(3):
            s=pref+str(j+1)
            for i in range(1,len(read(run.n.manifest(s))['episodes'])+1):
                p=location(s,'shot_history_safe',i)
                with gzip.open(p/'trace.jsonl.gz','rt') as fd:f=json.loads(fd.readline())
                if domain(f['allies'],f['visible_enemies']):
                    cases.append((s,i,episode(p)['sc2_seed']))
    run.n.write(HERE/'acquire_protocol.json',json.loads(json.dumps(dict(selected=cases,selection='all compact 5-alive native training spawns with >=2 Stalkers and >=3 team-visible opponents on the first frame; outcome independent',arms={a:run.n.sha(run.n.arm_path(a)) for a in ARMS},remaining_episodes='controller calls original policy from the first beat, since guard is false'))))
    jobs=[(s,a,i) for s,i,k in cases for a in ARMS]
    for workers in [4,2,1]:
        entries=[j for j in jobs if not (run.n.home(*j)/'complete.json').is_file()]
        if not entries:break
        try:
            with ProcessPoolExecutor(workers) as pool:
                results=[pool.submit(run.batch,entries[i:i+5]) for i in range(0,len(entries),5)]
                for f in as_completed(results):f.result()
            break
        except Exception:
            if workers==1:raise
    from compare import native
    stats={a:Counter() for a in ARMS};rows=[]
    for s,i,seed in cases:
        b,bt,d=native(s,'shot_history_safe',i);r=dict(seed=seed,panel=s,i=i,base=b['outcome'],replay=str((d/'episode.SC2Replay').relative_to(HERE)),alternatives={})
        for a in ARMS:
            n,nt,nd=native(s,a,i);assert all(b[k]==n[k] for k in ('initial_state_sha256','scenario_sha256','sc2_seed'))
            diff=nt[0]['actions']!=bt[0]['actions'];rescue=n['outcome']=='win' and b['outcome']!='win';lost=n['outcome']!='win' and b['outcome']=='win'
            if not diff:assert [x['actions'] for x in nt]==[x['actions'] for x in bt] and b['outcome']==n['outcome']
            c=stats[a];c.update(dict(n=1,original=int(b['outcome']=='win'),wins=int(n['outcome']=='win'),changed=int(diff),rescue=int(rescue),lost=int(lost)))
            r['alternatives'][a]=dict(outcome=n['outcome'],first_action=nt[0]['actions'],original_action=bt[0]['actions'],telemetry=nt[0]['tactic'],replay=str((nd/'episode.SC2Replay').relative_to(HERE)))
        rows.append(r)
    print('scenes',len(cases),'results',stats)
    (HERE/'reports/acquire_opening.json').write_text(json.dumps(dict(results=stats,rows=rows),indent=1))
if __name__=='__main__':main()
