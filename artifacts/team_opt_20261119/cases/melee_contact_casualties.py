"""Read permanent loss events from the three development pairs with different winners."""
from collections import Counter
from hashlib import sha256
import json
from math import ceil

import mpyq
from s2protocol import versions
from melee_contact_effects import COHORTS, GAMES, HERE, source


def first_deaths(split, index, arm, expected_seed, divergence):
    scene = GAMES / split / arm / f"{index:03d}"
    receipt = json.loads((scene / 'completion.json').read_text())
    folder = scene / str(receipt['attempt'])
    game, rows = source(split, arm, index)
    assert game['sc2_seed'] == expected_seed
    replay = folder / 'episode.SC2Replay'
    assert sha256(replay.read_bytes()).hexdigest() == game['replay_sha256']
    mpq = mpyq.MPQArchive(str(replay))
    decoder = versions.build(75689)
    units = {}
    events = []
    for ev in decoder.decode_replay_tracker_events(mpq.read_file('replay.tracker.events')):
        key = (ev.get('m_unitTagIndex'), ev.get('m_unitTagRecycle'))
        if ev['_event'].endswith('UnitBornEvent'):
            kind = ev['m_unitTypeName'].decode()
            if kind in ('Colossus', 'Zealot', 'Stalker'):
                units[key] = (ev['m_controlPlayerId'], kind)
        if ev['_event'].endswith('UnitDiedEvent') and key in units:
            side, kind = units[key]
            loop = ev['_gameloop']
            events.append(dict(side=side, kind=kind, step=max(1, ceil((loop-2)/8)), loop=loop))
    assert Counter(u[0] for u in units.values()) == {1:5,2:5}
    assert Counter(e['side'] for e in events) == {1:game['info']['dead_allies'],2:game['info']['dead_enemies']}
    events.sort(key=lambda e:e['loop'])
    def pick(side, start):
        return next((e for e in events if e['side']==side and e['step']>=start), None)
    allies_first = pick(1, 0)
    public = next((r['step'] for r,s in zip(rows,rows[1:]) if len(s['allies'])<len(r['allies'])),None)
    if public is not None:
        assert public == allies_first['step']
    return dict(win=game['outcome']=='win',replay_sha256=game['replay_sha256'],
                enemy_first=pick(2,0),ally_first=allies_first,
                enemy_first_from_divergence=pick(2,divergence),ally_first_from_divergence=pick(1,divergence))


def main():
    diagnostic=json.loads((HERE/'melee_contact_effects.json').read_text())
    result=[]
    for r in diagnostic['cases']:
        if not r['delta']:continue
        assert r['split'] in COHORTS
        manifest=GAMES.parent/'manifests'/f"{r['split']}.json"
        episodes=json.loads(manifest.read_text())['episodes']
        index=next(e['index']+1 for e in episodes if e['sc2_seed']==r['seed'])
        reports={a:first_deaths(r['split'],index,a,r['seed'],r['step']) for a in ('split_muster','melee_contact')}
        result.append(dict(seed=r['seed'],split=r['split'],step=r['step'],result_delta=r['delta'],reports=reports))
    assert len(result)==3
    (HERE/'melee_contact_casualties.json').write_text(json.dumps(dict(
        window='SC2 tracker; ceil((game_loop-2)/8); both whole-game first and first at/after branch',
        pairs=result),indent=2)+'\n')
    for row in result:
        for a,r in row['reports'].items():
            print(row['seed'],row['step'],a,{k:(v['step'],v['loop'],v['kind']) if v else None for k,v in r.items() if isinstance(v,dict) or v is None})

if __name__=='__main__':
    main()
