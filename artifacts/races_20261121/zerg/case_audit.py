"""Verify independent public state and provenance for development samples cited in reports."""
from analyze import *
import hashlib
errors=[];count=0;hashes=[];seeds=set()
for s in ('dev','refine','devB','devC','devD'):
    for p in (HERE/'games'/s).glob('*/*/result.json'):
        d=read(p);seeds.add(d['seed']);i=int(p.parent.name);g=read(HERE/(s+'.json'))['episodes'][i]
        ok=d['seed']==g['sc2_seed'] and d['scenario']==g['sha256']
        for n,k in [('trace.gz','trace'),('episode.SC2Replay','replay')]:
            ok=ok and hashlib.sha256((p.parent/n).read_bytes()).hexdigest()==d[k]
        if not ok:errors.append(str(p))
        hashes.append(d['replay']);count+=1
out=dict(development_games=count,distinct_development_seeds=len(seeds),hashes_match=(count-len(errors)),errors=errors,aggregate_sha256=hashlib.sha256(''.join(sorted(hashes)).encode()).hexdigest());print(out);(HERE/'dev_artifact_audit.json').write_text(json.dumps(out,indent=2))
