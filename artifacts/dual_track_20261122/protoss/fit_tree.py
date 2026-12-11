"""Learn a signed paired-win tree for a named library policy at its own first disagreement."""
import gzip
import json
import math
from pathlib import Path
from collections import Counter, defaultdict
from runner import HERE,ROOT,OLD,native,BASE
from features import extract, leaf

ARCH = ROOT/'artifacts/races_20261121/protoss'
SPEC = ARCH.parent/'specialist'
ARMS = ['protected_quorum','duo_chain']
TRAIN = ('learn','arch_D','arch_V')
CHECK = ('check','fresh','arch_X')

def folder(root,split,arm,i):
    path=root/'games'/split/arm/f'{i:03}'
    if not (path/'completion.json').exists():return None
    rec=native.read(path/'completion.json')
    return path/str(rec['attempt'])

def read_pair(path):
    r = native.read(path/'result.json')
    assert (r['episode']['complete'] and r['episode']['balance_audit']['passed']
            and native.sha(path/'trace.jsonl.gz')==r['trace_sha'])
    with gzip.open(path/'trace.jsonl.gz','rt') as f:
        return r['episode'],[json.loads(l) for l in f]

def data(split):
    catalog=native.read(OLD/'manifests'/f'{split}.json')
    records=[];included=0;both=0;nodiff=0
    for i,entry in enumerate(catalog['episodes'],1):
        if split.startswith('arch_'):
            k=split[5:]
            if 'colossus' in entry['episode_config']['team_gen']['ally_team']:
                relative=folder(SPEC,k,'covered_blend',i) or folder(ARCH,k,'covered_blend',i)
            else:relative=folder(ARCH,k,'four_unit',i)
        else:relative=folder(OLD,split,BASE,i)
        if not relative:continue
        arms={a:folder(OLD,split,a,i) for a in ARMS}
        if not any(arms.values()):continue
        orig,raw=read_pair(relative);included+=1;both+=all(arms.values())
        for a,path in arms.items():
            if not path:continue
            result,rows=read_pair(path)
            assert orig['initial_state_sha256']==result['initial_state_sha256']
            assert orig['sc2_seed']==result['sc2_seed']==entry['sc2_seed']
            assert orig['scenario_sha256']==result['scenario_sha256']==entry['sha256']
            for j,(r,c) in enumerate(zip(raw,rows)):
                assert all(r[key]==c[key] for key in ('before','masks','allies','visible_enemies','p0'))
                if r['actions']==c['actions']:continue
                f,actor,target=extract(r,r['actions'],c['actions'],a)
                records.append(dict(seed=orig['sc2_seed'],split=split,step=j+1,arm=a,f=f,actor=actor,target=target,baseline=orig['outcome'],alternative=result['outcome'],y=int(result['outcome']=='win')-int(orig['outcome']=='win')))
                break
            else:
                assert len(raw)==len(rows) and orig['outcome']==result['outcome'];nodiff+=1
    return records,dict(origin_scenes=included,scenes_with_both_packages=both,nondiverging_arms=nodiff,diverging_arms=len(records))

def build(rows,depth=0):
    def stats(xs):
        tot=sum(x['w'] for x in xs);y=sum(x['w']*x['y'] for x in xs)
        return tot,y
    mass,weighted=stats(rows)
    base=dict(n=len(rows),unique_seeds=len({r['seed'] for r in rows}),gain=sum(r['y']>0 for r in rows),loss=sum(r['y']<0 for r in rows),value=round(weighted/(mass+3),5))
    if depth>=3 or len(rows)<26 or mass<14:return base
    options=[]
    for key in rows[0]['f']:
        values=sorted({r['f'][key] for r in rows})
        if len(values)<2:continue
        cuts=sorted(set(values[max(0,min(len(values)-2,round((len(values)-1)*q)))] for q in [0,.15,.33,.5,.67,.85,1]))
        for val in cuts:
            lo=[r for r in rows if r['f'][key]<=val];hi=[r for r in rows if r['f'][key]>val]
            if min(len({r['seed'] for r in x}) for x in (lo,hi))<8:continue
            ml,yl=stats(lo);mh,yh=stats(hi)
            gain=yl**2/(ml+3)+yh**2/(mh+3)-weighted**2/(mass+3)
            options.append((gain,key,val,lo,hi))
    if not options:return base
    gain,key,val,lo,hi=max(options,key=lambda opt:opt[:3])
    if gain<.08:return base
    base.update(feature=key,threshold=val,left=build(lo,depth+1),right=build(hi,depth+1))
    return base

def evaluation(records,tree):
    picks=[r for r in records if leaf(tree,r['f'])['value']>0]
    return dict(opportunities=len(records),chosen=len(picks),gains=sum(r['y']==1 for r in picks),losses=sum(r['y']==-1 for r in picks),all_gains=sum(r['y']==1 for r in records),all_losses=sum(r['y']==-1 for r in records))

if __name__=='__main__':
    rows=[];counts={}
    for split in (*TRAIN,*CHECK):
        records,counts[split]=data(split);rows.extend(records)
    train=[r for r in rows if r['split'] in TRAIN]
    devtest=[r for r in rows if r['split'] in CHECK]
    assert not ({r['seed'] for r in train}&{r['seed'] for r in devtest})
    freq=Counter(r['seed'] for r in train)
    for r in train:r['w']=1/freq[r['seed']]
    tree=build(train)
    native.write(HERE/'tree.json',dict(tree=tree,features='first difference of shadow controller; each candidate one decision to commit, highest positive predicted paired net gain, never commit undifferentiated commands',training=TRAIN,check=CHECK))
    native.write(HERE/'tree_training.json',dict(sets=counts,rows=rows,eval={s:evaluation([r for r in rows if r['split']==s],tree) for s in counts},evidence='one row per policy and episode at first change; whole-branch effects include later commands. Archived opportunities are nonuniform. Separate prospective tests evaluate actual two-policy competition.'))
    print(counts);print('train',evaluation(train,tree),'check',evaluation(devtest,tree));print('root',tree.get('feature'),tree.get('threshold'))
