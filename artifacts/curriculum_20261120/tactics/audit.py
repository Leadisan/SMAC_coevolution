"""Paired replay audit. Hidden target orders are loaded only after native games finish."""
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import sys
from run_games import HERE, ROOT, BASE, run, read, write
sys.path.insert(0,str(ROOT/'artifacts/opponent_skill_audit_20261120/local'))
import inspect_windows as local
from results import comparison, checked
from behavior import submitted_move, ordered, fired, compare_prefix
run.HERE=run.native.HERE=HERE
local.tracker.home=run.home


def enclosed(row, target, actors):
    if len(actors)<3:
        return False
    ox,oy=row['visible_enemies'][target][1]
    angles=sorted(math.atan2(row['allies'][a][1][1]-oy,row['allies'][a][1][0]-ox) for a in actors)
    gaps=[b-a for a,b in zip(angles,angles[1:])]+[angles[0]+2*math.pi-angles[-1]]
    return max(gaps)<math.pi-.001


def moments(split,arm,i,ep,rows):
    deaths=local.tracker.deaths(split,arm,i)
    dl=min((d['step'] for d in deaths),default=len(rows))
    assert Counter(d['side'] for d in deaths)==Counter(friendly=ep['info']['dead_allies'],enemy=ep['info']['dead_enemies'])
    frames=[local.frame(r,rows[j+1]) for j,r in enumerate(rows[:-1])]
    pre=[f for f in frames if f['step']<dl]
    windows=[(f['step'],sorted(set.intersection(*(set(g['isolated']) for g in pre[j:j+3]))))
             for j,f in enumerate(pre[:-2])]
    windows=[(s,e) for s,e in windows if e]
    active=[]
    mechanism=Counter()
    pulls=[]
    trace=None
    seed=ep['sc2_seed']
    source=HERE/'offline'/arm/'games'/f'{seed}.json.gz'
    if source.is_file():
        trace=json.loads(gzip.decompress(source.read_bytes()))
        assert trace['replay_sha256']==ep['replay_sha256']
    for j,(r,f) in enumerate(zip(rows,frames)):
        nxt=rows[j+1];t=r.get('tactic',{});phase=t.get('phase','base')
        a,e=t.get('actor'),t.get('target')
        if phase not in ('incumbent','base','release'):
            active.append(r['step'])
        if phase in ('form','wait','gather'):
            mechanism['opening_steps']+=1
            mechanism['move_realized']+=sum(submitted_move(r,nxt,b) for b in r['allies'])
            mechanism['wait_steps']+=phase=='wait'
        if r['step']<dl and any(enclosed(r,k,m) for k,m in f['support'].items()):
            mechanism['enclosed_during_predeath']+=1
        if phase=='isolate':
            moved=submitted_move(r,nxt,a)
            after=local.frame(nxt,rows[j+2] if j+2<len(rows) else None)
            mechanism['attempt']+=1
            mechanism['move_realized']+=moved
            mechanism['fewer_visible_sources_after_real_move']+=moved and len(after['sources'])<len(f['sources'])
            mechanism['same_target_stable_after_real_move']+=moved and any(0<s-r['step']<=3 and e in kids for s,kids in windows)
        if phase=='pull':
            moved=submitted_move(r,nxt,a)
            mechanism['attempt']+=1
            mechanism['move_realized']+=moved
            anchor=t['anchor']
            pold=r['visible_enemies'].get(e);pnew=nxt['visible_enemies'].get(e)
            closer=bool(pold and pnew and math.dist(pnew[1],anchor)+.05<math.dist(pold[1],anchor))
            pursued=None if trace is None else [e,a] in trace['frames'][j]['enemy_targets']
            bait_approached=bool(moved and a in nxt['allies'] and math.dist(nxt['allies'][a][1],anchor)+.05<math.dist(r['allies'][a][1],anchor))
            pulls.append(dict(step=r['step'],actor=a,target=e,bait_moved_to_anchor=bait_approached,
                              enemy_moved_to_anchor=closer,targeted_bait=pursued,
                              enemy_shots_at_bait=None if trace is None else sum((x,y)==(e,a) for _,x,y in trace['frames'][j]['confirmed'])))
        if phase=='handoff' and t['why']=='coverage':
            cover=t['coverage']
            native_shooters={b for k in range(j,min(j+3,len(rows)-1)) for b in cover
                if b in rows[k]['allies'] and ordered(rows[k],b,e) and fired(rows[k],rows[k+1],b)}
            mechanism['handoff']+=1
            mechanism['cover_shooters']+=len(native_shooters)
            mechanism['at_least_two_cover_fire']+=len(native_shooters)>=2
            chased=any(p['target']==e and p['targeted_bait'] and p['bait_moved_to_anchor'] and p['enemy_moved_to_anchor'] for p in pulls)
            mechanism['pursuit_then_two_cover_fire']+=bool(chased and len(native_shooters)>=2)
    if pulls:
        mechanism['enemy_order_and_both_converged']+=sum(bool(p['targeted_bait'] and p['bait_moved_to_anchor'] and p['enemy_moved_to_anchor']) for p in pulls)
    return dict(stable=bool(windows),windows=windows[:8],deaths=ep['info']['dead_allies'],foe_deaths=ep['info']['dead_enemies'],
                first_death=dl,phases=Counter(r.get('tactic',{}).get('phase','base') for r in rows),active=bool(active),
                first_active=min(active,default=None),mechanism=mechanism,pulls=pulls,
                first_contact=next(((f['step'],f['sources'],f['shots']) for f in pre if f['sources']),None))


def audit(split,arm,n):
    rows=[]
    for i,sc in enumerate(read(run.manifest(split))['episodes'][:n],1):
        old,baseline=checked(split,BASE,i,sc);new,variant=checked(split,arm,i,sc)
        assert old['initial_state_sha256']==new['initial_state_sha256']
        j=compare_prefix(baseline,variant)
        for idx in range(len(baseline) if j is None else j+1):
            assert baseline[idx]['p0']==variant[idx]['p0']
        if j is None:assert old['outcome']==new['outcome']
        def divergence(seq):
            if j is None:return None
            q=seq[j]
            return dict(step=q['step'],actions=q['actions'],visible_ids=list(q['visible_enemies']),
                        phase=q.get('tactic',{}),own_hp_shield=sum(sum(u[2:4]) for u in q['allies'].values()))
        rows.append(dict(seed=sc['sc2_seed'],scene=i,baseline=old['outcome'],candidate=new['outcome'],initial=old['initial_state_sha256'],
                     divergence=j+1 if j is not None else None,
                     before=divergence(baseline),after=divergence(variant),
                     old=moments(split,BASE,i,old,baseline),new=moments(split,arm,i,new,variant)))
    m=comparison([dict(r,actual_first_divergence=r['divergence'],overrides=int(r['divergence'] is not None)) for r in rows])
    for side in ('old','new'):
        events=Counter();games=Counter();phases=Counter()
        for r in rows:
            z=r[side];events.update(z['mechanism']);games.update(k for k,v in z['mechanism'].items() if v)
            phases.update(k for k,v in z['phases'].items() if v)
        m[side]=dict(stable=sum(r[side]['stable'] for r in rows),deaths=sum(r[side]['deaths'] for r in rows),
                     foe_deaths=sum(r[side]['foe_deaths'] for r in rows),active=sum(r[side]['active'] for r in rows),
                     mechanism_events=events,mechanism_games=games,phase_games=phases)
    m.update(stable_gained=sum(r['new']['stable'] and not r['old']['stable'] for r in rows),
             stable_lost=sum(r['old']['stable'] and not r['new']['stable'] for r in rows),divergent=sum(r['divergence'] is not None for r in rows))
    # Keep first-pass without enemy orders separate from verified playback.
    suffix='_observed' if (HERE/'offline'/arm/'games'/f"{rows[-1]['seed']}.json.gz").exists() else ''
    out=HERE/'reports'/f'{split}_{n}_{arm}{suffix}'
    write(out.with_suffix('.json'),m)
    write(out.with_suffix('.pairs.json'),rows)
    print(arm,m['net'],m['old']['stable'],m['new']['stable'],m['new']['mechanism_games'],flush=True)


if __name__=='__main__':
    split,arms,count=sys.argv[1:]
    for a in arms.split(','):audit(split,a,int(count))
