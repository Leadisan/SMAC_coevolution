"""Read only finished, verified V13 second round development interventions."""
from pathlib import Path
from collections import defaultdict
from paper_coev.coev_v13.common import DIR,read,sha,digest
from paper_coev.coev_v13.treefit import fit,MODES
import json
folder=Path(__file__).resolve().parent
jobs=defaultdict(dict)
for f in DIR.glob('jobs/*_dev_learn2_256_*/ok.json'):
    j=read(f.parent/'job.json')
    assert j['kind']=='dev' and j['panel']=='learn2_256'
    assert read(f)==dict(code=0,sha=sha(f.parent/'result.json'),job=digest(j))
    mode=j['lib']['2']['router']['mode']
    jobs[j['seed']][mode]=f.parent/'result.json'
summary={}
for s,v in sorted(jobs.items()):
    if len(v)<len(MODES):continue
    facts=folder/f'gate_s{s}.json'
    if not facts.exists():
        d=fit({k:read(v[k]) for k in MODES},'2')
        facts.write_text(json.dumps(d,indent=2)+'\n')
    d=read(facts)
    e=d['evidence']
    print(s,e['eligible'],list(e['fixed_wins'].values()),e['eligible_oof_wins_by_depth'],e['depth_cap'],len(e['leaves']))
