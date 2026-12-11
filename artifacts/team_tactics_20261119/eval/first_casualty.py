"""Audit first permanent deaths in complete native development replays of one fixed tactic."""
from collections import Counter
import gzip
import json
from math import ceil
from statistics import median
import sys

import mpyq
from s2protocol import versions
from native import HERE,STUDY,arm_path,home,manifest,read,sha,verify
sys.path.insert(0,str(STUDY))
from formation import REGISTRY, DIAMETER_LIMIT, initial_diameter

DECODER=versions.build(75689)
TYPES={'Zealot','Stalker','Colossus'}


def load(arm,i):
    path=home('dev',arm,i)
    receipt=read(path/'completion.json')
    folder=path/str(receipt['attempt'])
    ep=read(folder/'result.json')
    assert receipt['sha']==sha(folder/'result.json') and read(folder/'exit.json')['code']==0
    assert ep['arm']==arm and ep['split']=='dev' and ep['episode']['complete'] and ep['arm_sha']==sha(arm_path(arm))
    assert ep['trace_sha']==sha(folder/'trace.jsonl.gz')
    with gzip.open(folder/'trace.jsonl.gz','rt') as f:
        rows=[json.loads(x) for x in f]
    game=mpyq.MPQArchive(str(folder/'episode.SC2Replay'))
    assert sha(folder/'episode.SC2Replay')==ep['archive']['replay_sha256']
    births={};deaths={}
    for ev in DECODER.decode_replay_tracker_events(game.read_file('replay.tracker.events')):
        event=ev['_event'];key=ev.get('m_unitTagIndex'),ev.get('m_unitTagRecycle')
        if event.endswith('UnitBornEvent'):
            kind=ev['m_unitTypeName'].decode()
            if kind in TYPES:births[key]=(ev['m_controlPlayerId'],kind)
        if event.endswith('UnitDiedEvent') and key in births:
            unit=births[key]
            assert key not in deaths
            loop=ev['_gameloop']
            deaths[key]={'owner':unit[0],'type':unit[1],'loop':loop,'step':max(1,ceil((loop-2)/8))}
    assert Counter(k[0] for k in births.values())=={1:5,2:5}
    assert all(x['owner'] in (1,2) for x in deaths.values())
    first_window=min((d['step'] for d in deaths.values()),default=None)
    first_loop=min((d['loop'] for d in deaths.values()),default=None)
    in_window=[d for d in deaths.values() if d['step']==first_window]
    def side(items):
        return {frozenset({1}):'ally',frozenset({2}):'enemy',frozenset({1,2}):'both',frozenset():'none'}[frozenset(it['owner'] for it in items)]
    public_first_ally=next((k for k,(a,b) in enumerate(zip(rows,rows[1:]),1) if len(a['allies'])>len(b['allies'])),None)
    first_ally=min((v['step'] for v in deaths.values() if v['owner']==1), default=None)
    if public_first_ally is not None: assert first_ally==public_first_ally,(i,arm,first_ally,public_first_ally)
    return dict(rows=rows,result=ep['episode']['outcome'],initial=ep['episode']['initial_state_sha256'],first_step=first_window,first_loop=first_loop,window_side=side(in_window),exact_side=side([d for d in in_window if d['loop']==first_loop]),deaths_in_first_window=in_window)


def brief(r):
    return {k:r[k] for k in ('result','first_step','first_loop','window_side','exact_side','deaths_in_first_window')}


def run(arm):
    scenes=read(manifest('dev'))['episodes']
    parts=('kite','muster_contact') if arm=='split_muster' else REGISTRY.get(arm.removeprefix('opening_'))
    pending=parts is not None and not all((home('dev',arm,i)/'completion.json').is_file() for i in range(1,65))
    rows=[]
    verified_steps=0
    for i,sc in enumerate(scenes,1):
        base=load('incumbent',i)
        diameter=initial_diameter([u[1] for u in base['rows'][0]['allies'].values()])
        group='compact' if diameter<=DIAMETER_LIMIT else 'spread'
        active=parts[0 if group=='compact' else 1] if parts else None
        cmp=load(active if pending else arm,i)
        assert base['initial']==cmp['initial']
        first=next((a['step'] for a,b in zip(base['rows'],cmp['rows']) if a['actions']!=b['actions']),None)
        if not pending and active:
            branch=load(active,i)
            assert branch['initial']==cmp['initial'] and brief(branch)==brief(cmp)
            def stable(r):
                return (r['before'],r['masks'],r['actions'],r['p0'],r['native'],r['owner'],r['target'],r['skill'],r['done'])
            assert [stable(r) for r in branch['rows']]==[stable(r) for r in cmp['rows']]
            assert all(r['tactic']['controller']==active and abs(r['tactic']['initial_allied_diameter']-diameter)<1e-8 for r in cmp['rows'])
            verified_steps+=len(cmp['rows'])
        rows.append(dict(seed=sc['sc2_seed'],scene=i,group=group,diameter=round(diameter,3),first_action_divergence=first,
                         baseline=brief(base),candidate=brief(cmp)))
    summary={}
    cases={}
    for group in ('compact','spread'):
        xs=[r for r in rows if r['group']==group]
        counts={}
        for k in ('baseline','candidate'):
            counts[k]=dict(wins=sum(r[k]['result']=='win' for r in xs),
                           window_side=dict(Counter(r[k]['window_side'] for r in xs)),
                           exact_side=dict(Counter(r[k]['exact_side'] for r in xs)),
                           median_first_death_step=median([r[k]['first_step'] for r in xs if r[k]['first_step'] is not None]))
        counts['paired_first_window_sides']=dict(Counter(r['baseline']['window_side']+'->'+r['candidate']['window_side'] for r in xs))
        summary[group]=counts
        for name,op in [('gain',lambda a,b:a!='win' and b=='win'),('lose',lambda a,b:a=='win' and b!='win'),('preserved',lambda a,b:a==b=='win')]:
            possible=[r for r in xs if op(r['baseline']['result'],r['candidate']['result'])]
            # Prefer a different first casualty from the original game when illustrating changed winners.
            if possible:
                q=next((r for r in possible if name!='preserved' and r['baseline']['window_side']!=r['candidate']['window_side']),possible[0])
                cases[group+'_'+name]=q
    out=dict(arm=arm,verified_native_steps_against_branch=verified_steps,dev_manifest_sha256=sha(manifest('dev')),source_package_sha256=sha(arm_path(arm)),from_component_replays=pending,window='eight native game loops per action, first starts at loop 2; tracker confirmed deaths',strata=summary,examples=cases,scenes=rows)
    path=HERE/'reports'/arm/'dev_first_casualty.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({'native_wrapper':not pending,'strata':summary,'examples':{k:(q['seed'],q['first_action_divergence'],q['baseline']['window_side'],q['candidate']['window_side']) for k,q in cases.items()}}))
if __name__=='__main__':run(sys.argv[1])
