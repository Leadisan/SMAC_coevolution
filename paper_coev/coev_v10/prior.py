"""Recompute the old rule comparison and derive common, observable hypotheses only."""
from pathlib import Path
import math
from collections import Counter,defaultdict
from .common import ROOT,DIR,sha,read,exact,require

TRIALS=ROOT/'artifacts/protoss95_glm_20261125/trials'
def prior():
    manifest=TRIALS/'manifests/nat1.json'
    m=read(manifest)
    ids=('k_kiteafter','s2_len64')
    arms={k:sha(TRIALS/'arms'/(k+'.json')) for k in ids}
    h=sha(manifest)
    totals=defaultdict(Counter)
    seen=set()
    for j,e in enumerate(m['episodes'],1):
        rows=[]
        for k in ids:
            p=TRIALS/'games/nat1'/k/f'{j:03d}'
            lock=read(p/'complete.json')
            f=p/str(lock['attempt'])/'result.json'
            a=read(f)
            require(sha(f)==lock['result'] and a['arm_sha']==arms[k] and a['manifest_sha']==h,'history receipt')
            ep=a['episode']
            require(ep['complete'] and ep['sc2_seed']==e['sc2_seed'],'history episode')
            rows.append(ep)
        require(rows[0]['initial_state_sha256']==rows[1]['initial_state_sha256'],'history pairing')
        require(e['sc2_seed'] not in seen,'duplicate')
        seen.add(e['sc2_seed'])
        cfg=e['episode_config']
        pts=cfg['ally_start_positions']['item']
        domain='wide' if max(math.dist(a,b) for a in pts for b in pts)>6. else 'tight'
        team='giant' if 'colossus' in cfg['team_gen']['ally_team'] else 'no_giant'
        a,b=[int(r['outcome']=='win') for r in rows]
        for group in ['all',domain,domain+'_'+team]:
            totals[group].update(n=1,k_kiteafter=a,s2_len64=b,saved=int(a>b),lost=int(b>a))
    require(len(seen)==2000,'wrong history size')
    rec=dict(arms=arms,manifest=h,env=m['env_args'],totals=totals)
    exact(DIR/'historical.json',rec)
    print(dict(totals))
if __name__=='__main__':prior()
