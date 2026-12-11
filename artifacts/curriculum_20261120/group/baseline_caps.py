"""All 48 independent baseline games: one original replay supplies every size's first public window."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
from absl import flags
from pysc2 import run_configs
from s2clientprotocol import sc2api_pb2 as sc
from native_groups import HERE,ROOT,read,write,sha
from replay_audit import active_order,MAP
import sys

def replay_scene(ctrl,idx):
    rawset={k:read(HERE/'games/confirm'/str(k)/f'devhold_{idx:03}'/'base/result.json') for k in range(2,6)}
    seed=rawset[2]['seed']; assert len({(r['seed'],r['scenario'],r['outcome'],r['steps']) for r in rawset.values()})==1
    opts={k:r for k,r in rawset.items() if r['binding']}
    if not opts:return {'seed':seed,'windows':{}}
    obsfile=HERE/rawset[2]['replay']; assert sha(obsfile)==rawset[2]['replay_sha']
    raw=obsfile.read_bytes()
    ctrl.start_replay(sc.RequestStartReplay(replay_data=raw,map_data=MAP.read_bytes(),observed_player_id=1,disable_fog=True,options=sc.InterfaceOptions(raw=True)))
    out={}; ranges={}
    for k,r in opts.items():
        b=r['binding'];st=2+(r['start']-1)*8; en=min(st+40,2+8*r['steps'])
        ranges[k]=(st,en)
        out[k]={'start':st,'end':en,'primary':b['primary'],'members':b['members'],'core':b['core'],'samples':[],
                'dead_by_end':r['measure'][-1][1][b['primary'][1:]][0]<=0,
                'skill_exit':r['exit'],'public_disappearance_before_timeout':r['exit']=='primary_absent',
                'joint_order_same_primary':any(sum(x['orders'][int(m[1:])]==6+int(b['primary'][1:]) for m in b['members'])>=2 for x in r['trace']),
                'core_order_same_primary':any(all(x['orders'][int(m[1:])]==6+int(b['primary'][1:]) for m in b['core']) for x in r['trace'])}
    # Deterministic replay of multiple independent baseline logs: verify tag, initial HP
    # and own cooldown exactly at EACH bound window before reusing one SC2 launch.
    mapping={row[3]:letter+i for letter,units in zip(['u','e'],next(iter(opts.values()))['measure'][0]) for i,row in units.items()}
    loops=sorted({x for st,en in ranges.values() for x in range(st,en+1)})
    prev={};last=0
    for loop in loops:
        ctrl.step(loop-last)
        obs=ctrl.observe().observation;assert obs.game_loop==loop
        units={mapping[u.tag]:u for u in obs.raw_data.units if u.tag in mapping}
        for k,(st,en) in ranges.items():
            if loop==st:
                for side,letter in zip(opts[k]['measure'][0],['u','e']):
                    for i,rec in side.items():
                        if rec[0]<=0:continue
                        u=units.get(letter+i); assert u is not None and abs(u.health-rec[0])<.01 and abs(u.shield-rec[1])<.01
                        if letter=='u':assert abs(u.weapon_cooldown-rec[2])<.01
            if not st<loop<=en:continue
            assert last+1==loop
            for a in out[k]['members']:
                u=units.get(a);p=prev.get(a)
                if not (p and u and u.weapon_cooldown>max(0,p.weapon_cooldown-1)+.25):continue
                target=mapping.get(active_order(u));was=mapping.get(active_order(p))
                out[k]['samples'].append({'loop':loop,'actor':a,'target':target if target and target==was else None})
        prev=units;last=loop
    for k,r in out.items():
        events=r['samples']; target=r['primary']; core=r['core']
        by={}
        for e in events:
            if e['target']:by.setdefault(e['target'],set()).add(e['actor'])
        r.update(any_two_confirmed_on_same=any(len(v)>=2 for v in by.values()),
                 at_least_two_confirmed_primary=len(by.get(target,[]))>=2,
                 both_core_confirmed_primary=set(core)<=by.get(target,set()),
                 at_least_three_same=any(len(v)>=3 for v in by.values()),
                 distinct_units_fired=len({e['actor'] for e in events}),
                 targets_confirmed=len(by),known_directed_shots=sum(e['target'] is not None for e in events),all_shots=len(events))
    return {'seed':seed,'windows':out}
def chunk(indices):
    if not flags.FLAGS.is_parsed():flags.FLAGS(['native-baseline-capability'])
    with run_configs.get(version='4.10.0').start(want_rgb=False) as ctrl:
        return [replay_scene(ctrl,i) for i in indices]
def run(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=[r for bundle in pool.map(chunk,[list(range(1,49))[i::workers] for i in range(workers)]) for r in bundle]
    out={}
    for k in range(2,6):
        c=[r['windows'][k] for r in rows if k in r['windows']]
        out[k]={'games':len(rows),'eligible':len(c),
                **{key:sum(bool(s[key]) for s in c) for key in ('joint_order_same_primary','core_order_same_primary','any_two_confirmed_on_same','at_least_two_confirmed_primary','both_core_confirmed_primary','at_least_three_same','dead_by_end','public_disappearance_before_timeout')},
                'disappeared_still_alive':sum(r['public_disappearance_before_timeout'] and not r['dead_by_end'] for r in c),
                'at_least_two_distinct_fired':sum(r['distinct_units_fired']>=2 for r in c),
                'at_least_three_distinct_fired':sum(r['distinct_units_fired']>=3 for r in c),
                'fired_at_multiple_targets':sum(r['targets_confirmed']>=2 for r in c),
                'all_candidate_group_members_fired':sum(r['distinct_units_fired']==k for r in c),
                'confirmed_direction_shots':sum(r['known_directed_shots'] for r in c),'all_weapon_resets':sum(r['all_shots'] for r in c)}
    write(HERE/'baseline_capability.json',{'condition':'First exactly k alive, at least 2 can physically and legally attack same visible target; 1 ready within 8 loops. Follow up up to 40 game loops, independent initial 48 openings. Aimed shots require cooldown reset with same target order on both adjacent raw replay frames. Missiles and splash are not individually assigned. Target death tracked in separate evaluator-only engine state.',
        'summary':out,'cases':rows})
    print(out,flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
