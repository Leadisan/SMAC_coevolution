"""Measure actual invocation of the three restricted interventions on natural dev games."""
from collections import Counter,defaultdict
import gzip,json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
EVAL=HERE.parent/'eval'
def game(split,arm,index):
    scene=EVAL/'games'/split/arm/f'{index:03d}';tag=json.loads((scene/'completion.json').read_text())
    folder=scene/str(tag['attempt'])
    with gzip.open(folder/'trace.jsonl.gz','rt') as f:rows=[json.loads(l) for l in f]
    episode=json.loads((folder/'result.json').read_text())['episode']
    return rows,episode

def run(arm):
    out=[];stats=Counter();by=defaultdict(Counter)
    for split in ['D1','D2']:
        for scene in range(1,65):
            rows,episode=game(split,arm,scene);base,old=game(split,'split_muster',scene)
            assert old['initial_state_sha256']==episode['initial_state_sha256']
            triggers=[]
            for r in rows:
                t=r['tactic'];e=t.get('event') or t.get('changed_owner')
                if e:
                    owner=t.get('owner') or t.get('changed_owner')
                    triggers.append(dict(step=r['step'],event=e,owner=owner,order=r['actions'][int(owner[1:])]))
            diff=(episode['outcome']=='win')-(old['outcome']=='win')
            if not triggers:
                assert old['outcome']==episode['outcome'] and len(base)==len(rows)
                assert all(x['actions']==y['actions'] for x,y in zip(rows,base))
            else:
                k=triggers[0]['step']-1
                assert all(x['before']==y['before'] and x['actions']==y['actions'] for x,y in zip(rows[:k],base[:k]))
                idx=int(triggers[0]['owner'][1:]);assert rows[k]['before']==base[k]['before']
                assert [a for j,a in enumerate(rows[k]['actions']) if j!=idx]==[a for j,a in enumerate(base[k]['actions']) if j!=idx]
            row=dict(seed=episode['sc2_seed'],split=split,scene=scene,triggers=triggers,win_delta=diff,old=old['outcome'],new=episode['outcome'])
            out.append(row)
            for c in (stats,by[split]):
                c.update(complete=1,triggers=len(triggers),triggered_games=bool(triggers),gain=diff==1,loss=diff==-1)
    summary=dict(counts=stats,by_cohort=by,rows=out)
    (HERE/f'{arm}_dev_triggers.json').write_text(json.dumps(summary,separators=(',',':')))
    print(arm,dict(stats),dict(by))
    print('Changes',[(r['seed'],r['triggers'],r['win_delta']) for r in out if r['win_delta']])

if __name__=='__main__':
    for variant in sys.argv[1:]:run(variant)
