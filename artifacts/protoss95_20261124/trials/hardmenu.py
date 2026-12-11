"""Test alternative mechanisms on every unsolved development opening and one matched native win."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import Counter
import json,sys,time
from pathlib import Path
import run
from compare import native
HERE=run.HERE
ARMS=['geometry_blend','pair_brief','guarded_model','region_guard','isolated_meet']
STAGES=['train1','train2','train3','trainextra1','trainextra2','trainextra3','trainbig1','trainbig2','trainbig3']
def select():
    audit=run.n.read(HERE/'reports/expanded600_failures.json')
    rows=[r for r in audit['rows'] if r['seed'] in audit['unresolved_seeds']]
    out={}
    for r in rows:
        out[r['seed']]=(r['panel'],r['idx'],'unresolved')
        pos=r['matched_success'];out[pos['seed']]=(pos['panel'],pos['idx'],'matched_win')
    return out
def launch(tasks,w):
    jobs=[tasks[i:i+6] for i in range(0,len(tasks),6)]
    with ProcessPoolExecutor(w) as ex:
        work=[ex.submit(run.batch,z) for z in jobs]
        for f in as_completed(work):f.result()
def main():
    samples=select()
    run.n.write(HERE/'hardmenu_protocol.json',dict(origins='Only development. All four reference policies must have already failed. Nearest actual win by allied roster, spread, separation and contact; repeated matched wins counted once.',roles={str(k):v[2] for k,v in samples.items()},arms={a:run.n.sha(run.n.arm_path(a)) for a in ARMS},source=run.n.sha(HERE/'reports/expanded600_failures.json')))
    jobs=[(s,a,i) for s,i,_ in samples.values() for a in ARMS]
    own=[(s,a,i) for s,a,i in jobs if not (a=='geometry_blend' and s.startswith('trainextra'))]
    for workers in (4,2,1):
        remain=[j for j in own if not (run.n.home(*j)/'complete.json').is_file()]
        if not remain:break
        try:launch(remain,workers);break
        except Exception:
            if workers==1:raise
            time.sleep(3)
    while any(not (run.n.home(*j)/'complete.json').exists() for j in jobs):time.sleep(3)
    out=[];stats={a:Counter() for a in ARMS};both=set()
    for seed,(s,i,role) in samples.items():
        me,b,home=native(s,'shot_history_safe',i);assert me['sc2_seed']==seed
        assert (me['outcome']=='win')==(role=='matched_win')
        row=dict(seed=seed,group=role,panel=s,i=i,arms={})
        for a in ARMS:
            ne,other,d=native(s,a,i);assert all(me[k]==ne[k] for k in ('sc2_seed','scenario_sha256','initial_state_sha256'))
            first=None
            for f,g in zip(b,other):
                assert all(f[k]==g[k] for k in ('step','allies','visible_enemies','before','masks'))
                if f['actions']!=g['actions']:
                    first={'step':f['step'],'old':f['actions'],'new':g['actions'],'allies':f['allies'],'visible':f['visible_enemies'],'first_skill':g['tactic']};break
            if first is None:assert me['outcome']==ne['outcome'] and len(other)==len(b)
            stats[a][role+'_wins']+=int(ne['outcome']=='win');stats[a][role+'_n']+=1
            if role=='unresolved' and ne['outcome']=='win':both.add(seed)
            row['arms'][a]=dict(result=ne['outcome'],first=first,replay=str((d/'episode.SC2Replay').relative_to(HERE)))
        out.append(row)
    res={'scope':'targeted developmental challenge','rescued_at_least_once':sorted(both),'groups':Counter(v[2] for v in samples.values()),'arms':stats,'rows':out}
    (HERE/'reports/hardmenu.json').write_text(json.dumps(res,indent=1));print({k:v for k,v in res.items() if k!='rows'})
if __name__=='__main__':main()
