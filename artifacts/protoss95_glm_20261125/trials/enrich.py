"""Screening panel: the natural openings (from one fresh seed range) whose PUBLIC opening parameters
match a filter, e.g. many Stalkers and a scattered spawn. Episodes keep their own seeds; nothing is
resampled. Use only for screening: acceptance stays on unfiltered natural panels."""
import sys,json,math
from itertools import combinations
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'artifacts/dual_track_20261122/protoss'))
import runner
from bridge.scenarios import generate_manifest,validate_manifest,digest
n=runner.native;runner.HERE=n.HERE=HERE
def make(name,count,seed,min_stalkers,dispersed):
    used=set()
    for p in (HERE/'manifests').glob('*.json'):
        for e in n.read(p)['episodes']:used.add(e['sc2_seed'])
    config=n.read(ROOT/'artifacts/dual_track_20261122/protoss/manifests/learn.json')['env_args']
    m=generate_manifest(config,count,seed)
    for e in m['episodes']:assert e['sc2_seed'] not in used,name
    keep=[]
    for e in m['episodes']:
        c=e['episode_config'];team=c['team_gen']['ally_team']
        pos=c['ally_start_positions']['item']
        wide=max((math.dist(a,b) for a,b in combinations(pos,2)),default=0.)>6.0
        if team.count('stalker')>=min_stalkers and (not dispersed or wide):keep.append(e)
    body={"version":1,"seed":seed,"env_args":m['env_args'],"episodes":keep}
    out=dict(body,sha256=digest(body));validate_manifest(out)
    n.write(n.manifest(name),out)
if __name__=='__main__':
    for spec in sys.argv[1:]:
        name,count,seed,stalkers,wide=spec.split(':')
        make(name,int(count),int(seed),int(stalkers),wide=='dispersed')
        print(name,len(n.read(n.manifest(name))['episodes']),'episodes')
