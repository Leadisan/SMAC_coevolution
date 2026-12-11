"""Check complete replay provenance, same-state decisions and paired whole-game effects."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from run import HERE, OLD, ROOT, SIZES, arm_path, guard, home, manifest, pins, read, sha, utc, verify, write
from results import checked, comparison


def paired(split,arm):
    guard(split,arm)
    data=[]
    for i,sc in enumerate(read(manifest(split))['episodes'],1):
        b,x=checked(split,'split_muster',i,sc);c,y=checked(split,arm,i,sc)
        assert b['initial_state_sha256']==c['initial_state_sha256']
        first=None
        for j,(r,s) in enumerate(zip(x,y),1):
            assert (r['before'],r['masks'],r['p0'])==(s['before'],s['masks'],s['p0'])
            if r['actions']!=s['actions']:
                first=j;break
        if first is None:assert len(x)==len(y) and b['outcome']==c['outcome']
        config=sc['episode_config'];roster=config['team_gen']['ally_team']
        assert roster==config['team_gen']['enemy_team']
        layout='surrounded' if all(pt==[16.,16.] for pt in config['ally_start_positions']['item']) else 'reflect'
        # 'overrides' counts actual steps diverging from the baseline until common histories cease:
        # only the first divergence is directly attributable, never later differences after branching.
        data.append(dict(split=split,scene=i,seed=sc['sc2_seed'],layout=layout,has_colossus='colossus' in roster,
            n_colossus=roster.count('colossus'),n_zealot=roster.count('zealot'),n_stalker=roster.count('stalker'),
            baseline=b['outcome'],candidate=c['outcome'],actual_first_divergence=first,overrides=int(first is not None),
            baseline_steps=b['steps'],candidate_steps=c['steps']))
    return data


def aggregate(split,arm):
    parts={'development':['D1','D2'],'confirmation':['A','B']}.get(split,[split])
    if any(p in ('A','B') for p in parts):guard('A',arm)
    records=[]
    folder=HERE/'reports'/arm
    for p in parts:
        rows=paired(p,arm)
        write(folder/f'{p}_pairs.json',rows)
        records.extend(rows)
    report=comparison(records)
    report['strata']={}
    for label,fn in [('split',lambda r:r['split']),('layout',lambda r:r['layout']),
                     ('has_colossus',lambda r:str(r['has_colossus'])),('layout_colossus',lambda r:f"{r['layout']}_{r['has_colossus']}")]:
        report['strata'][label]={v:comparison([r for r in records if fn(r)==v]) for v in sorted({fn(r) for r in records})}
    if split=='confirmation':
        report['promotion']=report['net']>0 and report['mcnemar_two_sided']<.05
        report['per_batch_70pct']=all(batch['candidate'].get('win',0)/batch['n']>=.7 for batch in report['strata']['split'].values())
    write(folder/f'{split}.json',report)
    print(arm,split,'wins',report['baseline'].get('win',0),report['candidate'].get('win',0),'gains/lost',report['gained'],report['lost'],'different',report['changed_games'],flush=True)
    return report


def seal(arm):
    from datetime import datetime
    selected=read(HERE/'selected.json')
    decision=datetime.fromisoformat(selected['utc'])
    folder=HERE/'reports'/arm;report=read(folder/'confirmation.json')
    assert report['n']==400 and selected['arm']==arm
    ordered=hashlib.sha256();codes=Counter();earliest=None;latest=None
    for split in ('A','B'):
        for i in range(1,SIZES[split]+1):
            for name in ('split_muster',arm):
                base=home(split,name,i);receipt=read(base/'completion.json')
                rd=base/str(receipt['attempt'])
                assert sha(rd/'result.json')==receipt['sha']
                attempts=[read(p) for p in base.glob('*/exit.json')]
                codes.update(x['code'] for x in attempts)
                ok=read(rd/'exit.json');assert ok['code']==0
                if name==arm:
                    start=datetime.fromisoformat(ok['started']);end=datetime.fromisoformat(ok['finished'])
                    assert start>=decision
                    earliest=start if earliest is None else min(earliest,start)
                    latest=end if latest is None else max(latest,end)
                ordered.update((sha(base/'completion.json')+receipt['sha']+'\n').encode())
    write(folder/'confirmation_seal.json',dict(arm=arm,complete_pairs=report['n'],complete_games=2*report['n'],
        candidate_first_start=earliest.isoformat(),candidate_last_finish=latest.isoformat(),selection=selected['utc'],
        attempts=codes,ordered_sha256=ordered.hexdigest(),files=pins(HERE/'selected.json',HERE/'protocol.json',folder/'confirmation.json',Path(__file__).resolve(),OLD/'results.py')))
if __name__=='__main__':
    action,*args=sys.argv[1:]
    {'report':aggregate,'seal':seal}[action](*args)
