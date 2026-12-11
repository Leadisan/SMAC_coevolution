"""Separate screened candidates and their unopened final panels."""
import json
from run import n,HERE,OLD,generate_manifest,validate_manifest
def geo(e):
    d=e['episode_config'];t=d['team_gen']
    return json.dumps((t['ally_team'],t['enemy_team'],d['ally_start_positions']['item'],d['enemy_start_positions']['item']),sort_keys=True)
if __name__=='__main__':
    old=set();seen=set()
    for folder in (HERE/'manifests',OLD/'manifests',HERE.parents[1]/'cycle_20261122/protoss/manifests',HERE.parents[1]/'races_20261121/protoss/manifests'):
        for p in folder.glob('*.json'):
            if p.stem.startswith('validbig'):continue
            for e in n.read(p)['episodes']:old.add(geo(e));seen.add(e['sc2_seed'])
    panels={}
    for j in range(3):
        name=f'validbig{j+1}';seed=295900000+1000*j
        m=generate_manifest(n.read(n.manifest('train1'))['env_args'],48,seed)
        validate_manifest(m)
        for e in m['episodes']:
            assert e['sc2_seed'] not in seen and geo(e) not in old
            seen.add(e['sc2_seed']);old.add(geo(e))
        n.write(n.manifest(name),m);panels[name]=n.sha(n.manifest(name))
    n.write(HERE/'largescreen_protocol.json',dict(panels=panels,n=144,purpose='Fresh development screening for larger decision-tree or targeted campaigns; official testbig left unopened.'))
