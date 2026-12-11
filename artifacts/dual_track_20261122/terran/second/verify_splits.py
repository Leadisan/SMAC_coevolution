import hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;PARENT=HERE.parent;ROOT=PARENT.parents[2]
def read(f):return json.loads(f.read_text())
def keys(e):
    c=e['episode_config'];rows=[c['team_gen']['ally_team'],c['team_gen']['enemy_team'],c['ally_start_positions']['item'],c['enemy_start_positions']['item']]
    return e['sc2_seed'],hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()
def main():
    s=set();g=set();prior=read(PARENT/'partition_audit.json')['prior_manifests']
    for f in [*[ROOT/path for path in prior],*sorted((PARENT/'panels').glob('*.json'))]:
        for e in read(f)['episodes']:
            a,b=keys(e);s.add(a);g.add(b)
    x=[]
    for f in sorted((HERE/'panels').glob('Fresh*.json')):
        n=0
        for e in read(f)['episodes']:
            seed,pattern=keys(e)
            assert seed not in s and pattern not in g
            s.add(seed);g.add(pattern);n+=1
        x.append({'panel':f.stem,'n':n,'seed_and_layout_overlap':0})
    freeze=read(HERE/'freeze.json')
    assert freeze['source']==hashlib.sha256((HERE/'second_lane.py').read_bytes()).hexdigest()
    assert freeze['runner']==hashlib.sha256((HERE/'round2.py').read_bytes()).hexdigest()
    for name,h in freeze['manifests'].items():assert h==hashlib.sha256((HERE/'panels'/(name+'.json')).read_bytes()).hexdigest()
    (HERE/'partition_audit.json').write_text(json.dumps(x,indent=2))
if __name__=='__main__':main()
