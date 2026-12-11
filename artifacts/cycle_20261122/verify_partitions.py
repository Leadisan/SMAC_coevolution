"""Check that recorded full native compositions and positions, as well as seeds, separate training and confirmation within each race."""
import hashlib,json,itertools
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def physical(ep):
    cfg=ep['episode_config']
    fields=[cfg['team_gen']['ally_team'],cfg['team_gen']['enemy_team'],cfg['ally_start_positions']['item'],cfg['enemy_start_positions']['item']]
    return hashlib.sha256(json.dumps(fields,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def load(paths):
    d=[]
    for p in paths:
        if p.exists():d.extend([(e['sc2_seed'],physical(e)) for e in read(p)['episodes']])
    return d
def check(race,root,formal,dev,extra=()):
    panels={name:load([root/(s+'.json') for s in ss]) for name,ss in formal.items()}
    development=load([root/(s+'.json') for s in dev]+list(extra))
    folds={'development':development,**panels};checks={}
    for a,b in itertools.combinations(folds,2):
        overlaps=[set(t[i] for t in folds[a])&set(t[i] for t in folds[b]) for i in range(2)]
        checks[a+'__'+b]=[len(z) for z in overlaps]
        assert not any(overlaps),(race,a,b,checks)
    for name,rows in panels.items():
        assert len(rows)==len(set(k for k,h in rows))==len(set(h for k,h in rows))==300,(race,name)
    return dict(sizes={k:len(v) for k,v in folds.items()},seed_and_exact_layout_overlap=checks)
if __name__=='__main__':
    root=HERE/'protoss/manifests';out={}
    out['protoss']=check('protoss',root,{'A':['A','B','C'],'B':['holdA','holdB','holdC']},['arch_D','arch_V','arch_X','arch_Y','learn','check','check2','fresh','verify','dev'])
    root=HERE/'terran/panels'
    out['terran']=check('terran',root,{'A':['A1','A2','A3'],'B':['B1','B2','B3']},[a.stem for a in root.glob('*.json') if not (len(a.stem)==2 and a.stem[0] in 'ABC' and a.stem[1].isdigit())])
    root=HERE/'zerg'
    out['zerg']=check('zerg',root,{'A':['confirm'],'B':['confirm2'],'C_reserved':['confirm3']},['train','dev','refine','blinddev','qualify','qualify3','qualify4'],[HERE/'swarm'/(s+'.json') for s in 'DVXY'])
    (HERE/'audited'/'partitions.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
