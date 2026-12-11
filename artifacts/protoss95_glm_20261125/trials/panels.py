"""Generate fresh natural-opening panels for this study; refuse any seed used before."""
import sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'artifacts/dual_track_20261122/protoss'))
import runner
from bridge.scenarios import generate_manifest,validate_manifest
n=runner.native;runner.HERE=n.HERE=HERE
BASE='giant_cover_switch'
def taken():
    used=set(json.loads((HERE/'used_seeds.json').read_text()))
    for p in (HERE/'manifests').glob('*.json'):
        for e in n.read(p)['episodes']:used.add(e['sc2_seed'])
    return used
def make(name,count,seed):
    used=taken()
    config=n.read(ROOT/'artifacts/dual_track_20261122/protoss/manifests/learn.json')['env_args']
    m=generate_manifest(config,count,seed);validate_manifest(m)
    for e in m['episodes']:assert e['sc2_seed'] not in used,name
    n.write(n.manifest(name),m);return m
if __name__=='__main__':
    for spec in sys.argv[1:]:
        name,count,seed=spec.split(':');m=make(name,int(count),int(seed));print(name,len(m['episodes']),'episodes')
