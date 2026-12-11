"""Review all expanded-development losses for the strongest single timing policy and its paired alternatives."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import json,math,gzip
from decision import BASE,HERE,opening,read
from learn import location,episode,frames
from dispatch import gap
STAGES=[f'{s}{i}' for s in ('train','trainextra','trainbig') for i in range(1,4)]
ARMS=[BASE,'forward_model','shot_history_safe','screen_orbit']
def total(v):return v[2]+v[3]
def inspect(rs):
    first=rs[0];roster=sorted(u[0] for u in first['allies'].values());initial=opening(first['allies'],first['visible_enemies'])
    loss=[]
    for f,g in zip(rs,rs[1:]):
        for k in set(f['allies'])-set(g['allies']):
            who=f['allies'][k];reachable=[e for e,v in f['visible_enemies'].items() if gap(v,who)<=.25]
            legal=lambda a,e:f['masks'][int(a[1:])][6+int(e[1:])]
            ready_support={a:[e for e in reachable if legal(a,e) and gap(u,f['visible_enemies'][e])<=.25] for a,u in f['allies'].items() if a!=k and u[4]<=8}
            ready_support={a:x for a,x in ready_support.items() if x}
            loss.append(dict(step=f['step'],actor=k,kind=who[0],hp=total(who),own_cooldown=who[4],command=f['actions'][int(k[1:])],enemy_cover=reachable,release_ready_helpers=ready_support,commands=f['actions'],team_hp=round(sum(total(z) for z in f['allies'].values()),1),visible_foe_hp=round(sum(total(z) for z in f['visible_enemies'].values()),1)))
    end=next((f for f in rs if len(f['allies'])==1 and len(f['visible_enemies'])==1),None)
    duel=None if end is None else dict(step=end['step'],us=next(iter(end['allies'].values())),them=next(iter(end['visible_enemies'].values())))
    return roster,initial,loss,duel
def main():
    cases=[];counts=Counter()
    for s in STAGES:
        for i in range(1,1+len(read(HERE/'manifests'/(s+'.json'))['episodes'])):
            pts=[location(s,a,i) for a in ARMS];ep=[episode(p) for p in pts]
            assert all(all(r[k]==ep[0][k] for k in ('sc2_seed','scenario_sha256','initial_state_sha256')) for r in ep)
            traces=frames(pts[2]);roster,init,loss,duel=inspect(traces)
            outs={a:r['outcome'] for a,r in zip(ARMS,ep)}
            for a,v in outs.items():counts[a]+=v=='win'
            alt={}
            for a in ('geometry_blend','guarded_model','giant_lock','screen_orbit','paired_cast','region_guard'):
                q=HERE/'games'/s/a/f'{i:03}'/'complete.json'
                if q.exists():
                    e=episode(location(s,a,i));assert e['scenario_sha256']==ep[0]['scenario_sha256'];alt[a]=e['outcome']
            p=pts[2]
            cases.append(dict(seed=ep[2]['sc2_seed'],panel=s,idx=i,initial=ep[2]['initial_state_sha256'],roster=roster,opening=init,terminal=ep[2]['outcome'],kills=ep[2]['info']['dead_enemies'],native_arms=outs,supplemental=alt,loss_windows=loss,one_vs_one=duel,
              trace=str((p/'trace.jsonl.gz').relative_to(HERE)),replay=str((p/'episode.SC2Replay').relative_to(HERE))))
    assert len(cases)==len({r['seed'] for r in cases})==600
    bad=[r for r in cases if r['terminal']!='win'];good=[r for r in cases if r['terminal']=='win']
    unresolved=[r for r in bad if not any(v=='win' for v in r['native_arms'].values())]
    def dist(a,b):
        af=a['opening'];bf=b['opening']
        return 4*sum(abs(a['roster'].count(k)-b['roster'].count(k)) for k in (4,73,74))+4*((af['diameter']>8)!=(bf['diameter']>8))+abs(af['diameter']-bf['diameter'])/10+abs(af['isolation']-bf['isolation'])/5+abs(af['first_contact']-bf['first_contact'])/6
    for r in bad:
        g=min(good,key=lambda q:dist(r,q))
        r['matched_success']={k:g[k] for k in ('seed','idx','panel','roster','trace','replay','loss_windows')}
    kinds=Counter((r['roster'].count(4),r['roster'].count(74),r['opening']['diameter']>8) for r in unresolved)
    out=dict(n=len(cases),wins=counts,clock_nonwins=len(bad),rescued_by_any_core=len(bad)-len(unresolved),all_core_nonwins=len(unresolved),unresolved_rosters=[dict(colossi=k[0],stalkers=k[1],spread=k[2],n=n) for k,n in kinds.most_common()],unresolved_seeds=[r['seed'] for r in unresolved],rows=bad)
    (HERE/'reports/expanded600_failures.json').write_text(json.dumps(out,ensure_ascii=False,indent=1));print({k:v for k,v in out.items() if k not in ('rows','unresolved_seeds')},flush=True)
if __name__=='__main__':main()
