from pathlib import Path
import sys,json
here=Path(__file__).resolve().parent;H=here.parent
sys.path.insert(0,str(H/'trials'));import run
maps=H/'trials/manifests';files=list(maps.glob('*.json'))
old=set();scenes=set()
for p in files:
    if p.name.startswith('validgeometry'):continue
    for e in run.n.read(p)['episodes']:old.add(e['sc2_seed']);scenes.add(e['sha256'])
cfg=run.n.read(maps/'train1.json')['env_args'];lock={}
for i in range(3):
    m=run.generate_manifest(cfg,32,295930000+1000*i);run.validate_manifest(m)
    for e in m['episodes']:
        assert e['sc2_seed'] not in old and e['sha256'] not in scenes
        old.add(e['sc2_seed']);scenes.add(e['sha256'])
    name=f'validgeometry{i+1}';run.n.write(run.n.manifest(name),m);lock[name]=m['sha256']
run.n.write(here/'prospective_panels.json',dict(role='independent development screening, 96 consecutive natural starts; no subset selection',maps=lock))
