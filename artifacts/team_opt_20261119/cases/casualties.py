"""Extract permanent first deaths from each paired SC2 replay."""
import json
import math
from collections import Counter
from pathlib import Path

import mpyq
from s2protocol import versions
from first_windows import CASES,HERE,folder,native

decoder=versions.build(75689)

def first(case):
    root=folder(*case)
    d=root/native.read(root/'completion.json')['folder']
    p=d/'episode.SC2Replay'
    assert native.sha(p)==native.read(d/'result.json')['native']['replay_sha256']
    archive=mpyq.MPQArchive(str(p))
    units={};deaths=[]
    for e in decoder.decode_replay_tracker_events(archive.read_file('replay.tracker.events')):
        ev=e['_event'];tag=(e.get('m_unitTagIndex'),e.get('m_unitTagRecycle'))
        if ev.endswith('UnitBornEvent'):
            kind=e['m_unitTypeName'].decode()
            if kind in ('Colossus','Zealot','Stalker'):units[tag]=(e['m_controlPlayerId'],kind)
        if ev.endswith('UnitDiedEvent') and tag in units:
            owner,kind=units[tag];loop=e['_gameloop']
            deaths.append(dict(side='ally' if owner==1 else 'enemy',unit=kind,loop=loop,step=max(1,math.ceil((loop-2)/8))))
    assert Counter(o for o,k in units.values())=={1:5,2:5}
    return [d for d in deaths if d['step']==min(x['step'] for x in deaths)]

out=[dict(seed=s,anchor=t,actor=u,move=first((s,0,'_')),attack=first((s,t,u))) for s,t,u in CASES]
native.write(HERE/'first_casualties.json',out)
for x in out:print(x)
