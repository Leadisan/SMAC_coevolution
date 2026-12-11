"""Post hoc offline replay endpoints at equal elapsed loops in each pair. No policy can read this module."""
from concurrent.futures import ProcessPoolExecutor
from statistics import mean
from pathlib import Path
import json,random,sys
from absl import flags
from pysc2 import run_configs
from s2clientprotocol import sc2api_pb2 as sc
from native_groups import HERE,ROOT,read,write,sha
from replay_audit import MAP

def both(ctrl,i):
    d=HERE/'games/scale/4'/f'devhold_{i:03}'
    pair={x:read(d/x/'result.json') for x in ['base','tree']};base=pair['base'];b=base['binding']
    if b is None:return None
    start=base['start']; length=min(r['steps']-start+1 for r in pair.values())
    horizons={n:min(n,length) for n in [5,10,20,30]};out={}
    for arm,r in pair.items():
        raw=HERE/r['replay'];assert sha(raw)==r['replay_sha']
        mapping={row[3]:letter+i for letter,units in zip(['u','e'],r['measure'][0]) for i,row in units.items()}
        ctrl.start_replay(sc.RequestStartReplay(replay_data=raw.read_bytes(),map_data=MAP.read_bytes(),observed_player_id=1,
             disable_fog=True,options=sc.InterfaceOptions(raw=True)))
        snaps={};last=0
        for duration in sorted(set([0]+list(horizons.values()))):
            loop=2+8*(start-1+duration)
            ctrl.step(loop-last);ob=ctrl.observe().observation;assert ob.game_loop==loop
            units={mapping[u.tag]:u for u in ob.raw_data.units if u.tag in mapping}
            hp={k:u.health+u.shield for k,u in units.items()}
            snap={'friendly_hp':sum(amount for k,amount in hp.items() if k.startswith('u')),
                  'enemy_hp':sum(amount for k,amount in hp.items() if k.startswith('e')),
                  'front_hp':hp.get(b['front'],0),'front_alive':int(b['front'] in hp),
                  'cover_hp':hp.get(b['cover'],0),'cover_alive':int(b['cover'] in hp),
                  'primary_alive':int(b['primary'] in hp),'unit_lead':sum(1 if k.startswith('u') else -1 for k in hp),
                  'ally_count':sum(k.startswith('u') for k in hp),'enemy_count':sum(k.startswith('e') for k in hp)}
            if duration==0:
                for side,letter in zip(r['measure'][0],['u','e']):
                    for idx,u in side.items():assert abs(hp.get(letter+idx,0)-u[0]-u[1])<.03
            snap['hp_lead']=snap['friendly_hp']-snap['enemy_hp'];snaps[duration]=snap;last=loop
        out[arm]=snaps
    delta={n:{m:out['tree'][amt][m]-out['base'][amt][m] for m in out['base'][amt]} for n,amt in horizons.items()}
    changed=any(t['orders']!=t['original'] for t in pair['tree']['trace'])
    return {'seed':base['seed'],'win_delta':int(pair['tree']['outcome']=='win')-int(base['outcome']=='win'),'changed':changed,'elapsed':horizons,'delta':delta}
def section(rows):
    return {str(h):{'n':len(rows),'full_window':sum(r['elapsed'][h]==h for r in rows),
         'mean_deltas':{key:round(mean(r['delta'][h][key] for r in rows),3) for key in rows[0]['delta'][h]}} for h in [5,10,20,30]}
def chunk(ids):
    if not flags.FLAGS.is_parsed():flags.FLAGS(['delayed-effect'])
    with run_configs.get(version='4.10.0').start(want_rgb=False) as ctrl:
        for i in ids:
            p=HERE/'delayed'/f'{i:03}.json'
            if not p.exists():write(p,both(ctrl,i))
def run(workers):
    starts=[list(range(1,301))[i::workers] for i in range(workers)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(chunk,starts):pass
    rows=[r for p in sorted((HERE/'delayed').glob('*.json')) if (r:=read(p))];assert len(rows)==283
    for r in rows:
        for field in ['delta','elapsed']:r[field]={int(k):v for k,v in r[field].items()}
    write(HERE/'delayed_effect.json',{'definition':'Independent 300 paired original/new episodes, inspect after completion. Conditional on original activation. Both branches share actual elapsed time up to first terminal, capped at 5/10/20/30 decisions. Net health includes shield regeneration. Counts use alive at this endpoint. Flip-only evidence is retrospective.', 'all_triggered':section(rows),'changed_only':section([r for r in rows if r['changed']]),'recovered':section([r for r in rows if r['win_delta']>0]),'lost':section([r for r in rows if r['win_delta']<0]),'cases':rows})
if __name__=='__main__':run(int(sys.argv[1]))
