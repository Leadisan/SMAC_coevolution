"""Versioned held-outs. No test outcomes are read by the planner."""
from paper_coev.coev_v9.stage1 import Exclusions, build_fresh_panel, validate_panel
from paper_coev.coev_v5.protocol_v5 import _identity
from paper_coev.protocol import case_to_spec
from .common import DIR,read,require,exact,digest
from paper_coev.coev_v53.study_v53 import candidates_generic

EXP='explore_192'
UNIT=('unit1_128','unit2_128','unit3_128')
PILOT=(None,'pilot2_128','pilot3_128')
CONF=(None,'confirm2_192','confirm3_192')
SMOKE=('smoke_48',)
FIT=(None,'learn2_256','learn3_256')
DEV=(EXP,*UNIT[1:],*PILOT[1:],*CONF[1:],*FIT[1:])
MAIN='blind_512'
TEST=(MAIN,'matched_256')
SPLITS=(*SMOKE,*DEV,*TEST)

def panel(name):
    require(name in SPLITS,'unknown split')
    p=validate_panel(read(DIR/'panels'/f'{name}.json'))
    require(p['sha256']==read(DIR/('trees.json' if name in FIT else 'splits.json'))['panels'][name],'panel changed')
    return p

def identities():
    return {_identity(case_to_spec(c)) for k in SPLITS for c in panel(k)['cases']}

def prepare():
    if not (DIR/'splits.json').exists():
        ex=Exclusions.historical()
        hashes={}
        for i,name in enumerate(k for k in SPLITS if k not in FIT):
            start=111000000+i*100000
            if name=='matched_256':
                from collections import Counter
                cases=[]
                seen=Counter()
                for c in candidates_generic('v14_'+name,start,30000,regime='in_dist',n_units=5):
                    t=c['reset_config']['team_gen']['ally_team']
                    k=(t.count('zealot'),c['geometry'])
                    if 'colossus' in t or k[0] not in [2,3] or seen[k]>=64 or ex.contains(c):continue
                    ex.add(c)
                    cases.append(dict(c,ep_idx=len(cases)))
                    seen[k]+=1
                    if len(cases)==256:break
                require(len(seen)==4 and min(seen.values())==64,'roster panel incomplete')
                x=validate_panel(dict(schema='paired-smacv2-panels-v1',study='bicoskill_v14',suite='v14_'+name,
                    race='protoss',regime='in_dist',n_units=5,seed=start,n_episodes=256,cases=cases,sha256=digest(cases)))
            else:
                x=build_fresh_panel(ex,'v14_'+name,start,int(name.split('_')[-1]),'in_dist',5)
                x['study']='bicoskill_v14'
            exact(DIR/'panels'/f'{name}.json',x)
            hashes[name]=x['sha256']
        exact(DIR/'splits.json',dict(panels=hashes,history=ex.files))
    if not (DIR/'trees.json').exists():
        ex=Exclusions.historical()
        hashes={}
        for i,name in enumerate(FIT[1:]):
            x=build_fresh_panel(ex,'v14_'+name,113000000+i*100000,256,'in_dist',5)
            x['study']='bicoskill_v14'
            exact(DIR/'panels'/f'{name}.json',x)
            hashes[name]=x['sha256']
        exact(DIR/'trees.json',dict(panels=hashes,history=ex.files))
    n=len(identities())
    require(n==sum(panel(k)['n_episodes'] for k in SPLITS),'overlap')
    print(n,'distinct environments | historical panels excluded',len(read(DIR/'splits.json')['history']))
if __name__=='__main__':prepare()
