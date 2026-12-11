from collections import Counter
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
all_stats={}
for s in (HERE/'evidence').glob('*'):
    for a in s.glob('*'):
        rows=[json.loads(p.read_text()) for p in sorted(a.glob('*.json'))]
        d=[r for r in rows if 'metrics' in r]; co=Counter((r['base'],r['candidate']) for r in rows)
        scores={}
        for team in ('ally','enemy'):
            arms={k:Counter() for k in ('base','candidate')}
            for r in d:
                for k in arms:arms[k].update(r['metrics'][team][k])
            scores[team]={k:dict(v) for k,v in arms.items()}
        all_stats[s.name+'/'+a.name]=dict(n=len(rows),changed=len(d),wins={str(k):v for k,v in co.items()},scores=scores,
              changed_outcomes=[(r['seed'],r.get('step'),r['base'],r['candidate']) for r in rows if r['base']!=r['candidate']])
if len(sys.argv)>1:(HERE/'summary.json').write_text(json.dumps(all_stats,indent=2)+'\n')
for arm,d in sorted(all_stats.items()):
    print(arm,d['n'],d['changed'],d['wins'])
    for k,v in d['scores'].items():
        x,y=v['base'],v['candidate']; print(k,', '.join(f'{z} {x.get(z,0):.0f}/{y.get(z,0):.0f}' for z in ('short_damage','short_shots','short_owner_damage','short_helper_damage','owner_shots_first_tick','later_owner_shots','owner_alive_end','short_switch_to_helper_while_owner_alive','short_threat_confirmed_shots_on_helpers')))
