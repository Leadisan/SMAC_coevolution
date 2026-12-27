"""Post-hoc replay. Binary decision at the first entry on paired V12 trajectories."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import json
import numpy as np
from paper_coev.coev_v12.common import DIR,STARTS,read,run_dir
from paper_coev.coev_v12.evidence import _alignment,tel
from paper_coev.coev_v13.contracts import relations
from paper_coev.coev_v13.viability import _state
from paper_coev.coev_v13 import treefit
from paper_coev.coev_v13.routing import choose
from paper_coev.coev_v10.report import combined
from paper_coev.protocol import assert_paired
OUT=Path(__file__).resolve().parent
FEATURES=('t','diameter','stalkers','zealots','giants','alive','radius','exposed','shooters','joint',
          'minhp','seen','team_vit','enemy_vit','visible_share','pair_gap','secondary_gap',
          'primary_vit','lead_vit','eligible','danger','hp','ready')

def at(t,j):
    frames=t['trace']
    q=frames[j]
    xy=np.array(frames[0]['pos'])
    members=np.array(q['roles'])=='3'
    types=frames[0]['types']
    seen=[v for v in q['enemy'] if v>=0]
    own=sum(q['hp'])
    s=_state(q,False)
    info=relations(s)
    x=dict(t=j,diameter=float(np.linalg.norm(xy[:,None]-xy,axis=2).max()),stalkers=types.count(0),
           zealots=types.count(1),giants=types.count(2),alive=q['alive'],radius=q['radius'],exposed=q['exposed'],
           shooters=q['ready'],joint=q['joint'],minhp=min(v for v in q['hp'] if v>0),seen=len(seen),
           team_vit=own,enemy_vit=sum(seen),visible_share=sum(seen)/(own+sum(seen)),eligible=int(members.sum()),
           danger=float(s['nearest_en_dist'][members].min()),hp=float(s['vit'][members].min()),
           ready=int(s['can_attack'][members].sum()))
    x.update({a:info[a] for a in ('pair_gap','secondary_gap','primary_vit','lead_vit')})
    assert set(x)==set(FEATURES)
    return x

def load(source):
    f=DIR/'jobs'/source
    a=read(f/'result.json')
    b=read(f/'job.json')
    return a,b

def rows(source,order):
    (act,ja),(old,jb)=[load(source[k]) for k in order]
    assert_paired(act,old)
    assert ja['base']==jb['base']
    assert [q for q in ja['plan'] if q['skill']!='3']==jb['plan']
    assert all(ja['lib'][k]==v for k,v in jb['lib'].items())
    result=[]
    for a,b in zip(act['episodes'],old['episodes'],strict=True):
        j=tel(a)['entries'].get('3')
        if j is None:
            assert tel(a)['actions_sha256']==tel(b)['actions_sha256'] and a['won']==b['won']
            x=None
        else:
            assert _alignment(tel(a)['trace'],tel(b)['trace'],j) is None
            x=at(tel(a),j)
        result.append((x,(int(a['won']),int(b['won'])),a['case_id']))
    return result,ja['plan']

def score(tree,x):
    return 1 if x is None else int(choose(tree,x)=='skip')

def run():
    lock=read(DIR/'test_lock.json')['index']['blind_512']
    scores={k:[] for k in ('fixed','cv','depth_two','direct','skip','oracle','actual_D')}
    info={}
    for seed in STARTS:
        src=read(run_dir(seed)/'decisions/D_plan3.json')['sources']
        xp,plan=rows(src,('new','old'))
        u,pu=rows(src,('unit_new','unit_old'))
        assert plan==pu
        dev=sorted(xp+u,key=lambda z:z[2])
        assert len(set(z[2] for z in dev))==320
        data=[(x,y,i%4) for i,(x,y,_) in enumerate(dev) if x is not None]
        with patch.object(treefit,'MODES',('direct','skip')),patch.object(treefit,'FEATURES',FEATURES):
            depth,validation=treefit._select(data)
            rules={k:treefit._grow(data,l) for k,l in (('fixed',0),('cv',depth),('depth_two',2))}
        h=lock[str(seed)]
        test,pt=rows(h,('add_only','r2'))
        assert plan==pt and len(test)==512
        full,_=load(h['D'])
        assert [z[2] for z in test]==[e['case_id'] for e in full['episodes']]
        scores['actual_D'].append(full['outcomes'])
        for i,k in enumerate(('direct','skip')):scores[k].append([y[i] for x,y,c in test])
        scores['oracle'].append([max(y) for x,y,c in test])
        for k,tree in rules.items():scores[k].append([y[score(tree,x)] for x,y,c in test])
        info[str(seed)]=dict(eligible_dev=len(data),eligible_test=sum(x is not None for x,y,c in test),
            discordant_dev=sum(y[0]!=y[1] for x,y,i in data),discordant_test=sum(y[0]!=y[1] for x,y,c in test),
            oof=validation,depth=depth,rules=rules,wins={k:sum(v[-1]) for k,v in scores.items()})
    y={k:np.asarray(a,dtype=int) for k,a in scores.items()}
    summary=dict(n=int(y['cv'].size),wins={k:int(v.sum()) for k,v in y.items()},details=info,differences={})
    for left,right in [('cv','fixed'),('cv','skip'),('cv','direct'),('depth_two','fixed'),('actual_D','skip'),('direct','skip'),('oracle','skip')]:
        delta=y[left]-y[right]
        summary['differences'][left+'-'+right]=dict(combined(delta),saved=int((delta>0).sum()),lost=int((delta<0).sum()))
    (OUT/'results.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary['wins'])
    for s,v in info.items():print(s,*[v[k] for k in ('eligible_dev','discordant_dev','eligible_test','discordant_test','depth')],v['wins'])
if __name__=='__main__':run()
