"""Observed changes to both armies' raw health and shields in eight decision windows."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import sys
from pathlib import Path
from run_games import HERE as MAIN, ROOT, read, sha, write, run, BASE
sys.path.insert(0,str(ROOT/'artifacts/opponent_skill_audit_20261120/opponent'))
import observe


def archive(here,split,index,arm):
    folder=here/'games'/split/arm/f'{index:03d}'
    receipt=read(folder/'completion.json');p=folder/str(receipt['attempt']);r=read(p/'result.json')
    assert sha(p/'result.json')==receipt['sha'] and sha(p/'episode.SC2Replay')==r['episode']['replay_sha256']
    tr=p/'trace.jsonl.gz';assert sha(tr)==r['trace_sha']
    return p/'episode.SC2Replay',r,[json.loads(s) for s in gzip.open(tr,'rt')]


def charge(ctrl,p,r,row,start,actor,target,viewer):
    last=r['archive']['game_loops']
    cut=min(last,start+64)
    ctrl.start_replay(observe.sc.RequestStartReplay(replay_data=p.read_bytes(),map_data=observe.MAP.read_bytes(),
        observed_player_id=viewer,disable_fog=True,options=observe.sc.InterfaceOptions(raw=True)))
    ctrl.step(start)
    allies={};foes={}
    prev={}
    changes={label:Counter() for label in ('first4','next4')}
    firing={label:Counter() for label in changes}
    for loop in range(start,cut+1):
        snap=ctrl.observe().observation
        assert snap.game_loop==loop,(loop,snap.game_loop)
        units={u.tag:u for u in snap.raw_data.units if u.unit_type in observe.KINDS}
        if loop==start:
            observe.align([u for u in units.values() if u.owner==1],row['allies'],allies)
            observe.align([u for u in units.values() if u.owner==2],row['visible_enemies'],foes)
        measure={tag:(u.owner,float(u.health),float(u.shield),float(u.weapon_cooldown)) for tag,u in units.items()}
        if loop>start:
            key='first4' if loop<=start+32 else 'next4'
            for tag,(side,h,s,cd) in prev.items():
                _,new_h,new_s,new_cd=measure.get(tag,(0,0,0,0))
                team='own' if side==1 else 'foe'
                loss=max(0,h-new_h)+max(0,s-new_s)
                changes[key][team]+=loss
                shot=tag in measure and new_cd>max(0,cd-1)+.25
                firing[key][team]+=shot
                if tag==allies[actor]:
                    changes[key]['bait']+=loss
                    firing[key]['bait']+=shot
                if tag==foes[target]:
                    changes[key]['bound_foe']+=loss
                    firing[key]['bound_foe']+=shot
        prev=measure
        if loop<cut:ctrl.step(1)
    return dict(hp_shield_damage=changes,actual_cooldown_resets=firing,loops_observed=cut-start)


def worker(arg):
    here,split,arm,records=arg
    observe.flags.FLAGS(['cost']) if not observe.flags.FLAGS.is_parsed() else None
    import os
    os.environ['SC2PATH']=str(ROOT/'StarCraftII')
    with observe.run_configs.get(version='4.10.0').start(want_rgb=False) as ctrl:
        for record in records:
            i,seed,j,a,e=record
            dest=here/'raw_exchange'/arm/split/f'{seed}.json'
            if dest.is_file():continue
            out={}
            for side,strategy in [('old',BASE),('new',arm)]:
                p,r,rows=archive(here,split,i,strategy)
                # Raw cooldown of the other player is masked even in a full-map replay.
                p2=charge(ctrl,p,r,rows[j],2+8*j,a,e,2)
                p1=charge(ctrl,p,r,rows[j],2+8*j,a,e,1)
                assert p1['hp_shield_damage']==p2['hp_shield_damage'] and p1['loops_observed']==p2['loops_observed']
                for window in ('first4','next4'):
                    for own in ('own','bait'):
                        p2['actual_cooldown_resets'][window][own]=p1['actual_cooldown_resets'][window][own]
                out[side]=p2
            write(dest,dict(seed=seed,step=j+1,actor=a,target=e,**out))
    return len(records)


def main(split,arm,n,workers):
    here=MAIN if split!='L64' else MAIN/'bait_64'
    root=here/'reports'
    paired=root/f'{split}_{n}_{arm}_observed.pairs.json'
    # Binding and first divergence are fully public; the hidden-order audit may still be running.
    if not paired.exists():paired=root/f'{split}_{n}_{arm}.pairs.json'
    q=read(paired)
    records=[]
    for r in q:
        if r['divergence'] is None:continue
        j=r['divergence']-1
        act=r['after']['phase']
        if not (act.get('actor') and act.get('target')):continue
        records.append((r['scene'],r['seed'],j,act['actor'],act['target']))
    chunks=[(here,split,arm,records[j::workers]) for j in range(min(len(records),workers))]
    with ProcessPoolExecutor(max_workers=workers) as ex:print(list(ex.map(worker,chunks)),flush=True)
    data=[read(here/'raw_exchange'/arm/split/f'{seed}.json') for _,seed,*_ in records]
    out={}
    for window in ('first4','next4'):
        out[window]={}
        for measure in ('hp_shield_damage','actual_cooldown_resets'):
            out[window][measure]={}
            for group in ('own','foe','bait','bound_foe'):
                def total(side):
                    return sum(row[side][measure][window].get(group,0) for row in data)
                old,new=total('old'),total('new')
                out[window][measure][group]=dict(old=old,new=new,delta=new-old)
    write(root/f'{split}_{n}_{arm}_raw_exchange.json',dict(divergent=len(data),n=n,summary=out,
        definition='Cumulative positive per-game-loop drops in health and shields, including remaining raw HP before observed death. Team totals count splash effects on each distinct damaged unit exactly once, with no actor attribution. Raw health is cross-checked on both replay perspectives. Each army uses its own player perspective for cooldown, since enemy cooldown is masked even with disabled fog. A reset is the firing unit cooldown rising more than natural decay; it does not name a victim. Each arm starts with the same native prefix, roles and observation; first/next four decisions are fixed elapsed intervals.'))
    print(out,flush=True)


if __name__=='__main__':
    split,arm,count,workers=sys.argv[1:]
    main(split,arm,int(count),int(workers))
