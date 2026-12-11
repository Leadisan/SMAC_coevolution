"""Measure global team exchange during the four decision intervals after the focus intervention."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from absl import flags
from pysc2 import run_configs
from s2clientprotocol import sc2api_pb2 as sc

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'opponent'))
from observe import KINDS, MAP, ROOT


def view(ctrl, raw, player, start, end):
    ctrl.start_replay(sc.RequestStartReplay(replay_data=raw,map_data=MAP.read_bytes(),observed_player_id=player,
                                           disable_fog=True,options=sc.InterfaceOptions(raw=True,score=False)))
    ctrl.step(start)
    before=None;initial=None; shots=0; losses=0.;gains=0.; first_loss=None;deaths=0
    for loop in range(start,end+1):
        obs=ctrl.observe().observation; assert obs.game_loop==loop
        units={u.tag:u for u in obs.raw_data.units if u.unit_type in KINDS and u.owner==player}
        if before is None:
            initial={str(tag):[u.unit_type,u.pos.x,u.pos.y,u.health,u.shield,u.weapon_cooldown] for tag,u in units.items()}
        else:
            for tag,u in before.items():
                now=units.get(tag);hp=now.health if now else 0.; shield=now.shield if now else 0.
                losses+=max(0.,u.health-hp)+max(0.,u.shield-shield)
                gains+=max(0.,hp-u.health)+max(0.,shield-u.shield)
                if now is None:
                    if first_loss is None:first_loss=loop
                    deaths+=1
                elif now.weapon_cooldown > max(0.,u.weapon_cooldown-1.)+.25:
                    shots+=1
        before=units
        if loop<end:ctrl.step(1)
    hp0=sum(v[3]+v[4] for v in initial.values());hp1=sum(u.health+u.shield for u in before.values());assert abs((hp0-hp1)-(losses-gains))<.05
    return dict(initial=initial,eff_hp_start=hp0,eff_hp_end=hp1,gross_hp_shield_loss=round(losses,4),gross_hp_shield_gain=round(gains,4),net_hp_shield_loss=round(hp0-hp1,4),observed_shots=shots,deaths=deaths,first_death_loop=first_loss)


def chunk(rows):
    if not flags.FLAGS.is_parsed():flags.FLAGS(['exchange'])
    os.environ['SC2PATH']=str(ROOT/'StarCraftII');config=run_configs.get(version='4.10.0');results=[]
    with config.start(want_rgb=False) as ctrl:
        for row in rows:
            result=dict(seed=row['seed'],step=row['step'],original=row['original'],arms={});start=2+8*(row['step']-1);duration=min([32]+[2+8*b['steps']-start for b in row['branches'].values()]);assert duration>=0
            result.update(start_loop=start,end_loop=start+duration,full_window=duration==32)
            for arm in ('focus','split'):
                path=HERE/'games'/str(row['seed'])/arm; expected=row['branches'][arm];
                folders=[p.parent for p in path.glob('*/episode.SC2Replay') if p.parent.joinpath('result.json').exists() and json.loads(p.parent.joinpath('result.json').read_text()).get('replay_sha')==expected['replay_sha']];assert len(folders)==1
                raw=(folders[0]/'episode.SC2Replay').read_bytes();assert sha256(raw).hexdigest()==expected['replay_sha'];arm_metrics=dict(outcome=expected['outcome'],replay_sha=expected['replay_sha']);
                for po,side in ((1,'friendly'),(2,'enemy')):arm_metrics[side]=view(ctrl,raw,po,start,start+duration)
                if duration==32 and 'friendly_hp4' in expected:assert abs(arm_metrics['friendly']['eff_hp_end']-expected['friendly_hp4'])<.051,(row['seed'],arm,expected['friendly_hp4'],arm_metrics['friendly']['eff_hp_end'])
                result['arms'][arm]=arm_metrics
            for side in ('friendly','enemy'):
                a,b=[result['arms'][arm][side].pop('initial') for arm in ('focus','split')];assert a==b,(row['seed'],side,'divergent prefix');
            results.append(result)
    return results


if __name__=='__main__':
    rows=json.loads((HERE/'pairs.json').read_text());workers=int(sys.argv[1]) if len(sys.argv)>1 else 12
    result=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for group in pool.map(chunk,[rows[i::workers] for i in range(workers)]):result.extend(group)
    result.sort(key=lambda r:r['seed']);totals={}; metrics=('gross_hp_shield_loss','gross_hp_shield_gain','net_hp_shield_loss','observed_shots','deaths')
    for arm in ('focus','split'):
        totals[arm]={side:{k:round(sum(r['arms'][arm][side][k] for r in result),4) for k in metrics} for side in ('friendly','enemy')}
    flipped=[r['seed'] for r in result if r['arms']['focus']['outcome']!=r['arms']['split']['outcome']]
    out=dict(pairs=len(result),complete_four_steps=sum(r['full_window'] for r in result),both_sides_prefix_matched=len(result),definitions='Matched endpoints and both players raw from each replay. Gross loss is sum of HP and shield decreases per unit per game loop, including last observed residual on death. Gross gain is accounted separately. Shots are detectable upward own cooldown resets; no per-attacker damage attribution. Common duration clipped at earlier terminal if necessary.',totals=totals,flipped=flipped,source_pairs_sha=sha256((HERE/'pairs.json').read_bytes()).hexdigest(),cases=result)
    (HERE/'exchange.json').write_text(json.dumps(out,separators=(',',':'))+'\n');print(totals,flipped,flush=True)
