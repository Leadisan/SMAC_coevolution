"""Descriptive facts from archived development baselines, using tracker deaths offline."""
import gzip
import json
import math
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median

import mpyq
from s2protocol import versions

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'artifacts/timing_cycle_20261119/data'
OUT=Path(__file__).resolve().parent
decoder=versions.build(75689)
cohorts=[(OLD/'manifest.json',lambda i,s:OLD/'games'/str(s)/'immediate'),(OLD/'policy_dev/manifest.json',lambda i,s:OLD/'policy_dev/games'/f'{i:03d}'/'P0')]
results=[]
for manifest_path,folder in cohorts:
    manifest=json.loads(manifest_path.read_text())
    for i,scene in enumerate(manifest['episodes'],1):
        scenario=scene['episode_config'];home=folder(i,scene['sc2_seed'])
        ep=json.loads((home/'receipt.json').read_text())['episode']
        units=scenario['team_gen']['ally_team'];assert units==scenario['team_gen']['enemy_team']
        kind='surrounded' if all(q==[16.,16.] for q in scenario['ally_start_positions']['item']) else 'reflect'
        arc=mpyq.MPQArchive(str(home/'episode.SC2Replay'))
        born={}; death=[]
        for event in decoder.decode_replay_tracker_events(arc.read_file('replay.tracker.events')):
            k=event['_event']
            tag=(event.get('m_unitTagIndex'),event.get('m_unitTagRecycle'))
            if k.endswith('UnitBornEvent'):
                born[tag]=event['m_controlPlayerId'],event['m_unitTypeName'].decode()
            if k.endswith('UnitDiedEvent') and tag in born:death.append((event['_gameloop'],*born[tag]))
        relevant=[e for e in death if e[1] in (1,2)]
        t=min(x[0] for x in relevant) if relevant else 10**6
        owners={x[1] for x in relevant if x[0]==t}
        casualty={frozenset([2]):'enemy_first',frozenset([1]):'ally_first',frozenset([1,2]):'same_loop',frozenset():'none'}[frozenset(owners)]
        with gzip.open(home/'trace.json.gz','rt') as stream: seq=json.load(stream)
        contact_windows=[]
        for row in seq:
            if row['game_loop']>=t:break
            b=row['public_before']; legal=[[e for e,x in enumerate(m[6:]) if x] for m in row['masks']]
            ready=[u['alive'] and u['cd']<=8 for u in b['units']]
            attack=[a-6 if a>=6 else None for a in row['actions']]
            shared=max((sum(e in opt and r for opt,r in zip(legal,ready)) for e in range(5)),default=0)
            issued=max((sum(e==a and r for a,r in zip(attack,ready)) for e in range(5)),default=0)
            if shared>=2:
                assert issued<=shared
                contact_windows.append((shared,issued))
        own_first=next((row for row in seq if any(u['alive'] and not v['alive'] for u,v in zip(row['public_before']['units'],row['public_after']['units']))),None)
        initial=seq[0]; victim_details=[]
        if own_first is not None and owners=={1}:
            r=next((x for x in seq if any(any(m[6:]) for m in x['masks'])),initial)
            ids=[k for k,(u,v) in enumerate(zip(own_first['public_before']['units'],own_first['public_after']['units'])) if u['alive'] and not v['alive']]
            for idx in ids:
                detail={}
                for when,ref in [('initial',initial),('contact',r),('death',own_first)]:
                    us=ref['public_before']['units'];u=us[idx];neighbors=[math.dist(u['position'],v['position']) for k,v in enumerate(us) if k!=idx and v['alive']]
                    if not neighbors: continue
                    detail[when]=dict(nearest=round(min(neighbors),3),within6=sum(d<=6 for d in neighbors),exposure=u['exposure'],step=ref['step'])
                victim_details.append(detail)
        positions=seq[0]['public_before']['units'];dispersion=max(math.dist(u['position'],v['position']) for u in positions for v in positions)
        results.append(dict(seed=scene['sc2_seed'],layout=kind,colossus=units.count('colossus'),zealot=units.count('zealot'),stalker=units.count('stalker'),victims=victim_details,step_first_death=(max(1,math.ceil((t-2)/8)) if relevant else None),outcome=ep['outcome'],allied_max_span=dispersion,first=casualty,first_death_loop=t,early_common=contact_windows[:3],first_types=[x[2] for x in relevant if x[0]==t]))
assert len({r['seed'] for r in results})==192
def tab(group):
    out=defaultdict(Counter)
    for s in results:out[group(s)][s['outcome']]+=1
    return dict(out)
def focus(group):
    xs=[r['early_common'] for r in group if r['early_common']]
    total=sum(len(r) for r in xs);ds=sum(w==v for r in xs for w,v in r)
    return dict(games=len(group),games_with_common=len(xs),common_windows=total,used_max_same_target=ds,windows_0=sum(v==0 for r in xs for _,v in r),windows_1=sum(v==1 for r in xs for _,v in r),median_game_fraction=median([sum(w==v for w,v in r)/len(r) for r in xs]) if xs else None)
s=dict(scenes=len(results),outcomes=tab(lambda r:'all'),by_layout=tab(lambda r:r['layout']),by_colossus=tab(lambda r:str(r['colossus'])),by_layout_colossus=tab(lambda r:f"{r['layout']}_{r['colossus']>0}"),by_first_death=tab(lambda r:r['first']),by_layout_first_death=tab(lambda r:r['layout']+'_'+r['first']),by_zealot=tab(lambda r:str(r['zealot'])),first_lost_type=tab(lambda r:','.join(sorted(r['first_types'])) if r['first']=='ally_first' else 'other'),focus={o:focus([r for r in results if r['outcome']==o]) for o in ('win','loss','draw')},unit_action_denom='First three pre-death decisions per game with >=2 living teammates cd<=8 having a legal attack on the same target. Used max only if at least this number of ready units issue attack to one target. Legal plus cooldown indicates a command opportunity, not damage.')
s['initial_and_early_geometry']={}
for kind in ('reflect','surrounded'):
    partition=[r for r in results if r['layout']==kind]; span=[r['allied_max_span'] for r in partition]
    vs=[v for r in partition for v in r['victims']]
    s['initial_and_early_geometry'][kind]=dict(median_initial_allied_span=median(span),min_initial_allied_span=min(span),max_initial_allied_span=max(span),first_death_median_step=median(r['step_first_death'] for r in partition if r['step_first_death'] is not None),ally_first_number=len(vs),casualty_contact_median_nearest=median(v['contact']['nearest'] for v in vs),casualty_contact_no_ally_within_6=sum(v['contact']['within6']==0 for v in vs),casualty_death_no_ally_within_6=sum(v['death']['within6']==0 for v in vs),casualty_initial_no_ally_within_6=sum(v['initial']['within6']==0 for v in vs),casualty_death_median_step=median(v['death']['step'] for v in vs))
(OUT/'dev_diagnosis.json').write_text(json.dumps(s,ensure_ascii=False,indent=2))
print(json.dumps(s,ensure_ascii=False))
