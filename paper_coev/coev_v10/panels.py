"""Versioned held-outs. No test outcomes are read by the planner."""
from paper_coev.coev_v9.stage1 import Exclusions, build_fresh_panel, validate_panel
from paper_coev.coev_v5.protocol_v5 import _identity
from paper_coev.protocol import case_to_spec
from .common import DIR,read,require,exact

EXP='explore_192'
UNIT=('unit1_128','unit2_128','unit3_128')
CONF=('confirm1_192','confirm2_192','confirm3_192')
SMOKE=('smoke_32','smoke6_8')
DEV=(EXP,*UNIT,*CONF)
MAIN='blind_600'
TEST=(MAIN,'fresh_192','roster_150','surrounded_150','scale6_150')
SPLITS=(*SMOKE,*DEV,*TEST)

def panel(name):
    require(name in SPLITS,'unknown split')
    p=validate_panel(read(DIR/'panels'/f'{name}.json'))
    require(p['sha256']==read(DIR/'splits.json')['panels'][name],'panel changed')
    return p

def identities():
    return {_identity(case_to_spec(c)) for k in SPLITS for c in panel(k)['cases']}

def prepare():
    if not (DIR/'splits.json').exists():
        ex=Exclusions.historical()
        hashes={}
        for i,name in enumerate(SPLITS):
            regime={'roster_150':'ood_roster','surrounded_150':'ood_spawn_surrounded'}.get(name,'in_dist')
            units=6 if name in ('smoke6_8','scale6_150') else 5
            x=build_fresh_panel(ex,'v10_'+name,41000000+i*100000,int(name.split('_')[-1]),regime,units)
            exact(DIR/'panels'/f'{name}.json',x)
            hashes[name]=x['sha256']
        exact(DIR/'splits.json',dict(panels=hashes,history=ex.files))
    n=len(identities())
    require(n==sum(panel(k)['n_episodes'] for k in SPLITS),'overlap')
    print(n,'distinct environments | historical panels excluded',len(read(DIR/'splits.json')['history']))
if __name__=='__main__':prepare()
