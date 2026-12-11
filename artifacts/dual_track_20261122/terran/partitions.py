"""Check distinct native seeds and starting armies/locations across old games and new split manifests."""
import hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
def keys(episode):
    e=episode['episode_config'];layout=[e['team_gen'].get('ally_team'),e['team_gen'].get('enemy_team'),
        e['ally_start_positions']['item'],e['enemy_start_positions']['item']]
    return episode['sc2_seed'],hashlib.sha256(json.dumps(layout,sort_keys=True,separators=(',',':')).encode()).hexdigest()
historic=set();starting=set();paths=[]
for base in (ROOT/'artifacts/cycle_20261122/terran/panels',ROOT/'artifacts/races_20261121/terran/manifests',ROOT/'artifacts/races_20261121/terran/panels'):
    for f in sorted(base.glob('*.json')):
        m=json.loads(f.read_text());e=m.get('episodes') if isinstance(m,dict) else None
        if e:
            k=list(map(keys,e));historic.update([x for x,y in k]);starting.update([y for x,y in k]);paths.append(str(f.relative_to(ROOT)))
summary={'prior_manifests':paths,'prior_distinct_terran_seeds':len(historic),'panels':{},'collisions':[]}
for f in sorted((HERE/'panels').glob('*.json')):
    m=json.loads(f.read_text());entries=list(map(keys,m['episodes']))
    seeds={x for x,y in entries};layouts={y for x,y in entries}
    assert len(seeds)==len(entries)==len(layouts)
    x=seeds&historic;y=layouts&starting
    if f.stem=='Binding':
        summary['reused_development_surgical_cases']={'n':len(entries),'existing_seeds':len(x),'existing_layouts':len(y)}
        assert len(x)==len(y)==len(entries)
        continue
    if x or y:summary['collisions'].append({'panel':f.stem,'seeds':sorted(x),'layouts':sorted(y)})
    summary['panels'][f.stem]={'n':len(entries),'prior_seed_overlap':len(x),'prior_layout_overlap':len(y)}
    historic.update(seeds);starting.update(layouts)
(HERE/'partition_audit.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
assert not summary['collisions']
print('previous',summary['prior_distinct_terran_seeds'],'new',summary['panels'])
