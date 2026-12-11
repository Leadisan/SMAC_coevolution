"""Learn a two-level causal action gate using exactly one changed decision per development opening."""
from collections import Counter
import gzip, hashlib, json, math
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ARC=ROOT/'artifacts/cycle_20261122/protoss/games'
TRIAL=HERE.parent/'trials/games'
GAMES=HERE/'development/games'
PANELS={'dev':96,'learn':96,'train1':24,'train2':24,'train3':24}
PREDICATES={
    'actor_kind':(4,73),'survivors':(2,3,4),'visible':(2,3,4),'changed':(1,),
    'gun_ready':(0,),'hp_frac':(.55,.8,.95),'old_attack':(0,),'old_in_range':(0,),
    'proposed_move':(0,),'proposed_attack':(0,),'under_fire':(0,),
    'other_ready':(1,2,3),'danger':(0,1,2),'next_shot':(0,1,2),
}

def data(split,total):
    rows=[]
    for i in range(1,total+1):
        base=(TRIAL if split.startswith('train') else ARC)/split/'giant_cover_switch'/f'{i:03}'/'1'
        pulse=GAMES/split/'pulse_current'/f'{i:03}'/'1'
        def read(d):return json.loads((d/'result.json').read_text())['episode']
        def frames(d):
            with gzip.open(d/'trace.jsonl.gz','rt') as f:return [json.loads(l) for l in f]
        old,new=read(base),read(pulse)
        assert all(old[k]==new[k] for k in ('sc2_seed','initial_state_sha256','scenario_sha256'))
        assert old['complete'] and new['complete']
        t,b=frames(pulse),frames(base)
        k=next((j for j,f in enumerate(t) if f.get('tactic',{}).get('features')),None)
        if k is None:
            assert [x['actions'] for x in t]==[x['actions'] for x in b] and old['outcome']==new['outcome']
            continue
        for f,g in zip(t[:k+1],b[:k+1]):
            for key in ['allies','visible_enemies','masks']:
                assert f[key]==g[key]
        assert [x['actions'] for x in t[:k]]==[x['actions'] for x in b[:k]]
        assert t[k]['actions']!=b[k]['actions']
        w=lambda e:int(e['outcome']=='win')
        rows.append(dict(split=split,seed=old['sc2_seed'],index=i,step=k+1,f=t[k]['tactic']['features'],
                         delta=w(new)-w(old),baseline=old['outcome'],alternative=new['outcome']))
    return rows

def fit(rows,depth=2):
    flips=sum(r['delta']!=0 for r in rows); gain=sum(r['delta'] for r in rows)
    # A leaf needs multiple wins and more support than one singular outcome flip.
    score=max(0.,gain-.5*math.sqrt(flips)-.6)
    best=score; tree={'take':bool(score),'n':len(rows),'wins_saved':sum(r['delta']==1 for r in rows),
                     'wins_lost':sum(r['delta']==-1 for r in rows)}
    if depth==0:return best,tree
    for name,thresholds in PREDICATES.items():
        for limit in thresholds:
            l=[r for r in rows if r['f'][name]<=limit];h=[r for r in rows if r['f'][name]>limit]
            if min(len(l),len(h))<12:continue
            q,lt=fit(l,depth-1);v,rt=fit(h,depth-1)
            if q+v-1.2>best+.00001:
                best=q+v-1.2;tree={'feature':name,'limit':limit,'yes':lt,'no':rt}
    return best,tree

def gate(tree,features):
    while 'take' not in tree:
        tree=tree['yes'] if features[tree['feature']]<=tree['limit'] else tree['no']
    return tree['take']

def summarize(rows,tree):
    used=[r for r in rows if gate(tree,r['f'])]
    return dict(offers=len(rows),taken=len(used),saved=sum(r['delta']==1 for r in used),
                lost=sum(r['delta']==-1 for r in used),base_saved=sum(r['delta']==1 for r in rows),
                base_lost=sum(r['delta']==-1 for r in rows))
def main():
    rows=[r for s,size in PANELS.items() for r in data(s,size)]
    assert len({r['seed'] for r in rows})==len(rows)
    release=fit(rows)[1];held={}
    for s in PANELS:
        fitted=fit([r for r in rows if r['split']!=s])[1]
        held[s]=dict(tree=fitted,metrics=summarize([r for r in rows if r['split']==s],fitted))
    (HERE/'development/pulse_labels.json').write_text(json.dumps(rows,indent=2))
    (HERE/'pulse_tree.json').write_text(json.dumps(release,indent=2))
    result=dict(total_openings=sum(PANELS.values()),offers=len(rows),training=summarize(rows,release),leave_panel_out=held,
                source_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (HERE/'development/pulse_fit.json').write_text(json.dumps(result,indent=2))
    print(release,result['training'],{k:v['metrics'] for k,v in held.items()})
if __name__=='__main__':main()
