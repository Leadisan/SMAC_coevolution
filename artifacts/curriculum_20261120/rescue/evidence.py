"""Compare first actual divergence, costs of withdrawing, fire and retargets using SC2 replays."""
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
from collections import Counter
from absl import flags
from pysc2 import run_configs
from s2clientprotocol import sc2api_pb2 as sc
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'artifacts/opponent_skill_audit_20261120/opponent'))
from observe import align, order_target, MAP, KINDS

def read(path):return json.loads(path.read_text())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def get(split,arm,idx):
    home=HERE/'games'/split/arm/f'{idx:03d}'
    receipt=read(home/'completion.json'); p=home/str(receipt['attempt'])
    assert receipt['sha']==digest(p/'result.json')
    r=read(p/'result.json');ep=r['episode']
    assert digest(p/'episode.SC2Replay')==ep['replay_sha256'] and digest(p/'trace.jsonl.gz')==r['trace_sha']
    assert ep['complete'] and ep['balance_audit']['passed']
    with gzip.open(p/'trace.jsonl.gz','rt') as f:rows=[json.loads(x) for x in f]
    return p,r,rows

def observe(ctrl,game,side,idx,window,bind):
    path,result,trace=game;raw=(path/'episode.SC2Replay').read_bytes()
    ctrl.start_replay(sc.RequestStartReplay(replay_data=raw,map_data=MAP.read_bytes(),observed_player_id=side,disable_fog=True,options=sc.InterfaceOptions(raw=True)))
    start=2+idx*8; end=result['archive']['game_loops'];lim=start+window
    ctrl.step(start);ally={};enemy={};prev={};prev_targets={};init={};m=Counter(); t0=None
    for loop in range(start,end+1):
        obs=ctrl.observe().observation;assert obs.game_loop==loop
        units=[u for u in obs.raw_data.units if u.unit_type in KINDS]
        friend={u.tag:u for u in units if u.owner==1}; foes={u.tag:u for u in units if u.owner==2}
        if loop==start:
            align(list(friend.values()),trace[idx]['allies'],ally)
            align(list(foes.values()),trace[idx]['visible_enemies'],enemy)
            owner=ally[bind['owner']];helpers={ally[i] for i in bind['helpers']};threat=enemy[bind['threat']]
            t0=order_target(foes[threat],friend)
            m['enemy_initially_targeted_owner']=int(t0==owner) if side==2 else 0
        cur=friend if side==1 else foes
        if loop==start:init={str(k):[v.health,v.shield,v.pos.x,v.pos.y,v.weapon_cooldown] for k,v in cur.items()}
        targets={tag:order_target(u,friend) for tag,u in foes.items()} if side==2 else {}
        if loop>start:
            stage='short' if loop<=lim else 'later'
            for tag,old in prev.items():
                unit=cur.get(tag);hp=unit.health if unit else 0.; sh=unit.shield if unit else 0.
                loss=max(0.,old.health-hp)+max(0.,old.shield-sh)
                m[stage+'_damage']+=loss
                did_fire=unit is not None and unit.weapon_cooldown>max(0.,old.weapon_cooldown-1.)+.25
                m[stage+'_shots']+=int(did_fire)
                if side==1 and tag==owner:
                    m[stage+'_owner_damage']+=loss;m[stage+'_owner_shots']+=int(did_fire)
                    if loop<=start+8:m['owner_shots_first_tick']+=int(did_fire)
                if side==1 and tag in helpers:m[stage+'_helper_damage']+=loss
                if side==2 and tag==threat:
                    if did_fire and targets.get(tag)==prev_targets.get(tag) and targets.get(tag) in helpers:
                        m[stage+'_threat_confirmed_shots_on_helpers']+=1
                    if t0==owner and targets.get(tag) in helpers and owner in friend:
                        m[stage+'_switch_to_helper_while_owner_alive']=1
        if loop==lim and side==1:m['owner_alive_short']=int(owner in friend)
        if loop==lim and side==2:m['threat_dead_short']=int(threat not in foes)
        if loop==end and side==1:m['owner_alive_end']=int(owner in friend)
        prev,prev_targets=cur,targets
        if loop<end:ctrl.step(1)
    return init,dict(m)

def compare(ctrl,split,arm,idx):
    b=get(split,'split_muster',idx);c=get(split,arm,idx)
    be=b[1]['episode'];ce=c[1]['episode']
    for k in ('sc2_seed','scenario_sha256','initial_state_sha256'):assert be[k]==ce[k]
    trace=b[2];other=c[2]
    out=dict(seed=be['sc2_seed'],index=idx,arm=arm,base=be['outcome'],candidate=ce['outcome'])
    div=None
    for i,(x,y) in enumerate(zip(trace,other)):
        assert (x['before'],x['masks'],x['p0'],x['allies'],x['visible_enemies'])==(y['before'],y['masks'],y['p0'],y['allies'],y['visible_enemies'])
        if x['actions']!=y['actions']:div=i;break
    if div is None:
        assert len(trace)==len(other) and out['base']==out['candidate']
        return out
    binding=other[div]['tactic']['intervention']
    assert trace[div]['actions']==binding['baseline']
    out.update(step=1+div,bind=binding)
    both={}
    window=min(32,b[1]['archive']['game_loops']-(2+8*div),c[1]['archive']['game_loops']-(2+8*div))
    out['short_loops']=window
    for side,team in ((1,'ally'),(2,'enemy')):
        x,xb=observe(ctrl,b,side,div,window,binding)
        y,yb=observe(ctrl,c,side,div,window,binding)
        assert x==y
        both[team]=dict(base=xb,candidate=yb)
    out['metrics']=both
    return out

def chunk(jobs):
    if not flags.FLAGS.is_parsed():flags.FLAGS(['rescue'])
    os.environ['SC2PATH']=str(ROOT/'StarCraftII')
    with run_configs.get(version='4.10.0').start(want_rgb=False) as ctrl:
        for s,a,i in jobs:
            file=HERE/'evidence'/s/a/f'{i:03d}.json'; file.parent.mkdir(parents=True,exist_ok=True)
            if file.exists():continue
            row=compare(ctrl,s,a,i)
            with file.open('x') as f:json.dump(row,f,separators=(',',':'))
if __name__=='__main__':
    s,arms,n,workers=sys.argv[1:];workers=int(workers); jobs=[(s,a,i) for i in range(1,int(n)+1) for a in arms.split(',')]
    with ProcessPoolExecutor(workers) as pool:list(pool.map(chunk,[jobs[i::workers] for i in range(workers)]))
