from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys
from dev_hooks import game,HERE,EVAL
sys.path.insert(0,str(EVAL.parent.parent/'team_tactics_20261119/eval'))
from first_casualty import DECODER,TYPES,mpyq,ceil


def first_dead(split,arm,index):
    scene=EVAL/'games'/split/arm/f'{index:03d}';tag=json.loads((scene/'completion.json').read_text())
    folder=scene/str(tag['attempt']);archive=mpyq.MPQArchive(str(folder/'episode.SC2Replay'))
    units={};deaths=[]
    for e in DECODER.decode_replay_tracker_events(archive.read_file('replay.tracker.events')):
        ev=e['_event'];k=(e.get('m_unitTagIndex'),e.get('m_unitTagRecycle'))
        if ev.endswith('UnitBornEvent'):
            name=e['m_unitTypeName'].decode()
            if name in TYPES:units[k]=(e['m_controlPlayerId'],name)
        if ev.endswith('UnitDiedEvent') and k in units:
            o,t=units[k];deaths.append((max(1,ceil((e['_gameloop']-2)/8)),o,t))
    return min((s for s,o,t in deaths if o==1),default=None),[list(z) for z in deaths if z[0]==min(t[0] for t in deaths)]


out=[]
for p in json.loads((HERE/'front_guard_dev_triggers.json').read_text())['rows']:
    if not p['triggers']:continue
    t=p['triggers'][0];s,i=p['split'],p['scene']
    sample={}
    for arm in ['split_muster','front_guard']:
        rows,ep=game(s,arm,i)
        # Start-of-frame obs at t+4 is after the four decisions t..t+3.
        q=min(len(rows)-1,t['step']+3);u=rows[q]['allies'].get(t['owner'])
        casualty,first_side=first_dead(s,arm,i)
        sample[arm]=dict(first_friendly_death=casualty,first_events=first_side,
            hp4=sum(u[2:4]) if u else 0,complete_window=rows[q]['step']==t['step']+4,
            owner_action=rows[t['step']-1]['actions'][int(t['owner'][1:])])
    out.append(dict(seed=p['seed'],delta=p['win_delta'],owner=t['owner'],step=t['step'],event=t['event'],results=sample))
(HERE/'front_guard_local.json').write_text(json.dumps(out,indent=2))
stats=Counter()
for p in out:
    x,y=p['results'].values()
    if x['complete_window'] and y['complete_window']:
        stats['hp_greater']+=x['hp4']<y['hp4']
        stats['hp_smaller']+=x['hp4']>y['hp4']
        stats['hp_same']+=x['hp4']==y['hp4']
    if p['delta']:print(p)
print(stats,Counter(p['event'] for p in out))
