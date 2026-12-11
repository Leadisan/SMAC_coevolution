"""Fit a pooled depth-three policy value tree on completely recomputed native alternative-game endings."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib
HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parents[1]/"cycle_20261122/zerg"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def put(p,data):p.write_text(json.dumps(data,indent=2))
import json
from collections import Counter
from sklearn.tree import DecisionTreeRegressor
from value_features import describe
def load():
    rows=[];provenance={}
    for f in sorted((PREVIOUS/'macrobranches/train').glob('*/*.json')):
        d=read(f)
        if d['source']!='fresh_seeded_CreateGame':
            f=PREVIOUS/'repaired'/f.relative_to(PREVIOUS)
            if not f.exists():continue
            d=read(f)
        assert d['source']=='fresh_seeded_CreateGame'
        ref=d['reference']
        options=[(o['mode'],4,o['roles'],o['val']) for o in d['options']]
        lock=PREVIOUS/'lockbranches/train'/f.parent.name/f.name
        if lock.exists():
            l=read(lock)
            assert l['seed']==d['seed'] and l['reference']['history']==ref['history']
            options += [('release',o['duration'],l['roles'],o['v']) for o in l['options'] if o['duration']!=4]
            provenance[str(lock)]=sha(lock)
        provenance[str(f)]=sha(f)
        for mode,duration,roles,v in options:
            if 'censored' in (ref['out'],v['out']):continue
            y=(v['out']=='win')-(ref['out']=='win')
            local=max(-1,min(1,(v['h8']-ref['h8'])/40))
            features=describe(d['allies'],d['enemies'],roles,mode,duration,d['t'])
            rows.append((d['seed'],d['t'],mode,duration,y,local,features))
    return rows,provenance
def main():
    rows,sources=load()
    features=list(rows[0][-1])
    def fit(rr):
        x=[[f[k] for k in features] for *_,f in rr]
        # Normalize complete openings to equal total weight; a trialled state has up to eight options.
        freq=Counter(z[0] for z in rr)
        tree=DecisionTreeRegressor(max_depth=3,min_samples_leaf=20,random_state=37)
        tree.fit(x,[y+.06*local for _,_,_,_,y,local,_ in rr],sample_weight=[1/freq[z[0]] for z in rr])
        tr=tree.tree_
        leaves=tree.apply(x)
        by_leaf={}
        for row,idx in zip(rr,leaves):
            seed,t,mode,duration,y,local,_=row
            stats=by_leaf.setdefault(idx,{}).setdefault(f"{mode}/{duration}",{})
            stats.setdefault(seed,[]).append(y+.06*local)
        def node(i):
            j=tr.feature[i]
            if j<0:
                value=float(tr.value[i,0,0])
                options={}
                for key,groups in by_leaf[i].items():
                    if len(groups)<4:continue
                    reward=sum(sum(returns)/len(returns) for returns in groups.values())
                    options[key]=(reward+12*value)/(len(groups)+12)
                return {'value':value,'samples':int(tr.n_node_samples[i]),'options':options}
            return {'feature':features[j],'threshold':float(tr.threshold[i]),'left':node(tr.children_left[i]),'right':node(tr.children_right[i])}
        return node(0)
    from value_features import score
    blocks=[]
    for fold in range(4):
        model=fit([z for z in rows if z[0]%4!=fold]);panel={}
        for seed,t,mode,dur,y,local,f in rows:
            if seed%4==fold:
                panel.setdefault((seed,t),[]).append((score(model,f,mode,dur),y,mode,dur))
        taken=[max(options,key=lambda o:o[0]) for options in panel.values()]
        accepted=[o for o in taken if o[0]>.025]
        blocks.append(dict(fold=fold,openings=len({s for s,t in panel}),states=len(panel),accepted=len(accepted),flips=Counter(o[1] for o in accepted)))
    put(HERE/'tree.json',dict(tree=fit(rows),minimum=.025,features=features))
    put(HERE/'training.json',dict(openings=len({r[0] for r in rows}),states=len({(r[0],r[1]) for r in rows}),options=len(rows),flips=Counter(r[4] for r in rows),group_holdouts=blocks,source_files=sources))
if __name__=='__main__':main()
