"""Fit a policy tree to full paired outcome matrices, with opening-grouped checks."""
from collections import Counter
from math import comb
import json,sys
from pathlib import Path
import run
from choices import ARMS,choose
H=run.HERE;n=run.n
FIELDS={'own_n':[2,3], 'visible_n':[2,3,4], 'shared_n':[2,3], 'return_gap':[0,1],
        'target_hp_gap':[0,24,70], 'stage':[16,24,36,48]}
for i in range(2):
    FIELDS.update({f'gun{i}_cooldown':[.25,4,8],f'gun{i}_hp_fraction':[.35,.6,.85],f'gun{i}_enemy_cover':[1,2,3],
                   f'gun{i}_direct':[0],f'gun{i}_on_threat':[0],f'gun{i}_giant':[0]})
def record(s,a,i):
    d=run.game_dir(s,a,i); seal=n.read(d/'complete.json');p=d/str(seal['attempt'])/'result.json'
    assert n.sha(p)==seal['sha'];result=n.read(p);ep=result['episode']
    assert ep['complete'] and ep['balance_audit']['passed'] and result['arm_sha']==n.sha(n.arm_path(a)) and result['trace_sha']==n.sha(p.with_name('trace.jsonl.gz')) and result['archive']['replay_sha256']==n.sha(p.with_name('episode.SC2Replay'))
    return p,ep
def first_change(t,u):
    for f,g in zip(t,u):
        assert all(f[k]==g[k] for k in ('step','before','allies','visible_enemies','masks'))
        if f['actions']!=g['actions']:
            diff=[i for i,(a,b) in enumerate(zip(f['actions'],g['actions'])) if a!=b]
            assert len(diff)==1
            return [f['step'],diff[0],g['actions'][diff[0]]]
    assert len(t)==len(u)
    return None
def profile(r,a,t,alt):
    start=t['step']-1;u=t['actors'][int(a[1])];e=t['targets'][int(a[3])]
    def window(tr):
        end=min(len(tr)-1,start+4)
        fu=tr[start]['allies'].get(u);gu=tr[end]['allies'].get(u)
        fe=tr[start]['visible_enemies'].get(e);ge=tr[end]['visible_enemies'].get(e)
        value=lambda x:round(x[2]+x[3],2) if x else None
        fired=0
        for f,g in zip(tr[start:end],tr[start+1:end+1]):
            previous,current=f['allies'].get(u),g['allies'].get(u)
            if current and previous and current[4]>max(0,previous[4]-8)+.5:fired+=1
        return dict(actor_hp_before=value(fu),actor_hp_after=value(gu),target_hp_before=value(fe),target_hp_after=value(ge),actor_cd_restarts=fired,observed_decision_intervals=end-start)
    return [window(r),window(alt)]
def matrix():
    out=[]
    for r in n.read(H/'train_spec.json'):
        p=run.ROOT/r['path'];bt=run.frames(p.with_name('trace.jsonl.gz'));ep=n.read(p)['episode']
        labels={a:r['outcome'] for a in ARMS};probes={}
        for a in [*r['branches'],'control']:
            if a=='control' and not (run.game_dir(r['split'],a,r['scene'])/'complete.json').exists():continue
            alt,res=record(r['split'],a,r['scene']);tr=run.frames(alt.with_name('trace.jsonl.gz'))
            assert all(res[k]==ep[k] for k in ('sc2_seed','scenario_sha256','initial_state_sha256'))
            assert first_change(bt,tr)==r['branches'].get(a)
            if a=='control':
                assert ep['outcome']==res['outcome'] and ep['steps']==res['steps'];continue
            assert tr[r['anchor']['step']-1]['tactic']['binding']==r['anchor']
            labels[a]=res['outcome']
            probes[a]={'path':str(alt.relative_to(run.ROOT)),'local':profile(bt,a,r['anchor'],tr)}
        out.append({**r,'outcomes':labels,'trials':probes})
    return out
def metrics(pairs):
    pairs=list(pairs)
    rescued=sum(not a and b for a,b in pairs);lost=sum(a and not b for a,b in pairs);changes=rescued+lost
    p=min(1.,2*sum(comb(changes,i) for i in range(min(rescued,lost)+1))/2**changes) if changes else 1.
    return dict(n=len(pairs),baseline_wins=sum(a for a,b in pairs),wins=sum(b for a,b in pairs),rescue=rescued,cost=lost,exact_p=p)
def performance(rows,fn):
    return metrics((r['outcome']=='win',r['outcomes'][fn(r)]=='win') for r in rows)
def best(rows):
    scores=[]
    for i,a in enumerate(ARMS):
        m=performance(rows,lambda _:a)
        v=m['rescue']-1.2*m['cost']; scores.append((v,-sum(a in r['branches'] for r in rows),-i,a))
    v,_,_,a=max(scores)
    return v,{'arm':a,'train_n':len(rows)}
def train(rows,depth=0):
    baseline,leaf=best(rows)
    if depth==3 or len(rows)<24:return leaf
    chosen=None;max_gain=1.5
    for name,values in FIELDS.items():
        for th in values:
            left=[r for r in rows if r['anchor']['features'][name]<=th];right=[r for r in rows if r['anchor']['features'][name]>th]
            if min(len(left),len(right))<12:continue
            lv,_=best(left);rv,_=best(right);gain=lv+rv-baseline
            if gain>max_gain+1e-8:
                max_gain=gain;chosen=(name,th,left,right)
    if chosen is None:return leaf
    name,t,left,right=chosen
    return dict(field=name,threshold=t,train_n=len(rows),left=train(left,depth+1),right=train(right,depth+1))
def edges(rows):
    out={}
    for pos,d in [(1,'actor'),(3,'target'),(5,'delay')]:
        examples=[]
        for arm in ARMS[1:]:
            if arm[pos]!='0':continue
            other=arm[:pos]+'1'+arm[pos+1:]
            m=metrics((r['outcomes'][arm]=='win',r['outcomes'][other]=='win') for r in rows)
            out[arm+'_'+other]=dict(dimension=d,**m)
            for r in rows:
                if r['outcomes'][arm]!=r['outcomes'][other]:
                    examples.append(dict(seed=r['seed'],first=arm,second=other,result=[r['outcomes'][arm],r['outcomes'][other]],anchor=r['anchor'],paths=[r['trials'].get(a,{}).get('path',r['path']) for a in (arm,other)]))
        n.write(H/(d+'_contrasts.json'),examples)
    return out
def fit():
    all_data=matrix();n.write(H/'matrix.json',all_data)
    prior=n.read(H.parent/'all_openings.json');reserved={r['initial'] for r in prior if r['role']!='development'}
    drop={r['seed'] for r in prior if r['role']=='development' and r['initial'] in reserved}
    data=[r for r in all_data if r['seed'] not in drop]
    tree=train(data);n.write(H/'tree.json',tree)
    _,static=best(data);static=static['arm']
    scores={a:performance(data,lambda r:a) for a in ARMS}
    print('tree',tree,'static',static)
    predicted=lambda tr,r:choose(tr,r['anchor']['features'])
    ins=performance(data,lambda r:predicted(tree,r));folds={}
    oof=[]
    for split in sorted({r['split'] for r in data}):
        fitrows=[r for r in data if r['split']!=split];test=[r for r in data if r['split']==split];current=train(fitrows)
        folds[split]=performance(test,lambda r:predicted(current,r))
        oof.extend((r['outcome']=='win',r['outcomes'][predicted(current,r)]=='win') for r in test)
    n.write(H/'training_result.json',dict(scores=scores,static=static,tree_train=ins,leave_panel_out=metrics(oof),folds=folds,one_factor=edges(data),controls=sum((run.game_dir(r['split'],'control',r['scene'])/'complete.json').exists() for r in all_data),physical=sum(len(r['branches']) for r in all_data),removed_initial_overlap=list(sorted(drop)),fitted=len(data)))
    run.register('learned')
    n.write(H/'validation_lock.json',dict(utc=n.utc(),static=static,model=n.sha(H/'tree.json'),arm_sha={a:n.sha(n.arm_path(a)) for a in [run.BASE,'learned',static]},panels={s:n.sha(n.manifest(s)) for s in ('valid1','valid2','valid3')}))
    print(ins,metrics(oof))
def audit():
    freeze=n.read(H/'validation_lock.json');assert freeze['model']==n.sha(H/'tree.json')
    rows=[]
    for s in freeze['panels']:
        for i in range(1,41):
            p,ep=record(s,run.BASE,i);bt=run.frames(p.with_name('trace.jsonl.gz'));anchor=next((w for f in bt if (w:=run.first_window(f))),None)
            r=dict(split=s,scene=i,seed=ep['sc2_seed'],initial=ep['initial_state_sha256'],outcome=ep['outcome'],path=str(p.relative_to(run.ROOT)),anchor=anchor,arms={})
            for a in ['learned',freeze['static']]:
                pa,ea=record(s,a,i);other=run.frames(pa.with_name('trace.jsonl.gz'));assert all(ep[k]==ea[k] for k in ('sc2_seed','scenario_sha256','initial_state_sha256'))
                diff=first_change(bt,other)
                selected=choose(n.read(H/'tree.json'),anchor['features']) if anchor and a=='learned' else a
                if diff:
                    assert anchor and selected!='control'
                    step=anchor['step']+int(selected[5]);actor=anchor['actors'][int(selected[1])];enemy=anchor['targets'][int(selected[3])]
                    assert diff==[step,int(actor[1:]),6+int(enemy[1:])]
                else:assert ep['outcome']==ea['outcome']
                r['arms'][a]=dict(outcome=ea['outcome'],path=str(pa.relative_to(run.ROOT)),diff=diff,selected=selected)
            rows.append(r)
    old=n.read(H.parent/'all_openings.json');assert not {r['seed'] for r in old}&{r['seed'] for r in rows}
    archive_initial={r['initial'] for r in old}; overlap=[r['seed'] for r in rows if r['initial'] in archive_initial]; summary['initial_audit']={'overlap_seeds':overlap,'distinct_in_new':len({r['initial'] for r in rows})}
    for a in ['learned',freeze['static']]:
        for sg in ['all',*freeze['panels']]:
            group=[r for r in rows if sg=='all' or r['split']==sg]
            m=metrics((r['outcome']=='win',r['arms'][a]['outcome']=='win') for r in group)
            m.update(baseline_outcomes=dict(Counter(r['outcome'] for r in group)),outcomes=dict(Counter(r['arms'][a]['outcome'] for r in group)),opportunities=sum(r['anchor'] is not None for r in group),changed=sum(r['arms'][a]['diff'] is not None for r in group))
            summary.setdefault(a,{})[sg]=m
    n.write(H/'validation_games.json',rows);n.write(H/'validation_result.json',summary)
    print(summary)
if __name__=='__main__':
    if sys.argv[1]=='fit':fit()
    if sys.argv[1]=='audit':
        summary={};audit()
