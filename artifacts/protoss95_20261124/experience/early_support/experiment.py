"""Construct all available early-support comparisons and freeze a public policy tree."""
import json
import math
from collections import Counter
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'conditional'
sys.path.insert(0,str(OLD))
import run as engine
import fit as factorial
from recovery import first_window, actual, ARMS, choose, reachable

engine.HERE=HERE
n=engine.n
n.HERE=HERE
os.environ['TMPDIR']=str(HERE/'tmp')
ROOT=engine.ROOT
BASE=engine.BASE
VALS=('valid1','valid2','valid3')
FIELDS={'step':[3,6,10,18], 'pressure':[2,3], 'visible':[2,3,4], 'victim_hp':[.4,.65,.85],
        'victim_ranged':[0], 'subject_giant':[0], 'threat_ranged':[0], 'helpers':[1,2,3]}
for i in (0,1):
    FIELDS.update({f'h{i}_eta':[1,2,4,6],f'h{i}_hp':[.5,.8],f'h{i}_melee':[0],
                   f'h{i}_shot':[0],f'h{i}_same':[0],f'h{i}_cover':[0,1,2]})
def register(a):
    lock=n.read(n.arm_path(BASE))
    lock.update(module=str((HERE/'recovery.py').relative_to(ROOT)),variant=a)
    for p in [HERE/'recovery.py',OLD/'choices.py']+([HERE/'tree.json'] if a=='learned' else []):
        lock['sources'].update(n.frozen(p))
    n.write(n.arm_path(a),lock)
    n.verify(lock['sources'])

def first(t):
    return next((anchor for f in t if (anchor:=first_window(f))),None)

def init():
    for name in ('manifests','arms','games','tmp'):
        (HERE/name).mkdir(exist_ok=True)
    n.write(n.arm_path(BASE),n.read(engine.OLD/'arms'/(BASE+'.json')))
    for split in ('dev','learn','check','fresh'):
        n.write(n.manifest(split),n.read(OLD/'manifests'/(split+'.json')))
    cfg=n.read(n.manifest('dev'))['env_args'];past=n.read(HERE.parent/'all_openings.json')
    existing={r['seed'] for r in past}
    existing.update(e['sc2_seed'] for s in VALS for e in n.read(OLD/'manifests'/(s+'.json'))['episodes'])
    for j,s in enumerate(VALS):
        p=n.manifest(s)
        if not p.exists():n.write(p,engine.generate_manifest(cfg,40,295410000+1000*j))
        m=n.read(p);engine.validate_manifest(m)
        assert not existing & {e['sc2_seed'] for e in m['episodes']}
    covered={r['seed'] for r in n.read(OLD/'train_spec.json')}
    rows=[]
    for r in past:
        if r['role']!='development':continue
        p=ROOT/r['path'];t=engine.frames(p.with_name('trace.jsonl.gz'));bound=first(t)
        if not bound:continue
        br={}
        for a in ARMS[1:]:
            s=bound['step']+int(a.endswith('wait'))
            if s>len(t):continue
            pair=actual(t[s-1],bound,a)
            if pair and t[s-1]['actions'][pair[0]]!=pair[1]:br[a]=[s,*pair]
        rows.append(dict(seed=r['seed'],split=r['split'],scene=n.read(p)['scene'],path=r['path'],
                         outcome=r['outcome'],earlier_window_only=r['seed'] not in covered,anchor=bound,branches=br))
    for a in ARMS:register(a)
    n.write(HERE/'train_spec.json',rows)
    protocol=dict(dev_all=282,training_opportunities=len(rows),development_outcomes=dict(Counter(r['outcome'] for r in rows)),
                  uncovered_24_with_opportunity=sum(r['outcome']=='loss' and r['earlier_window_only'] for r in rows),
                  uncover_24_actionable=sum(r['outcome']=='loss' and r['earlier_window_only'] and bool(r['branches']) for r in rows),
                  physical=sum(len(r['branches']) for r in rows),controls=sum(i%17==0 for i in range(len(rows))),
                  fields=FIELDS,tree_depth=3,min_leaf=12,split_penalty=1.5,loss_cost=1.2,
                  design='First pre-own-death geometric 2+-threat opportunity with no friendly ready in one beat and already in legal weapon range to the threats. Nearest and second by time-to-weapon-line independently cross now / one incumbent step then reevaluate. Names bound on entry. One changed helper cardinal move at most.',
                  confirmation='Three fresh natural openings blocks of 40, no window and unchanged included. Freeze before any scoring. Compare incumbent versus fitted tree and best fixed pulse. No preselection by winner or roster.',
                  overlap_exclusion=[271200033],validation_seed0=[295410000,295411000,295412000])
    n.write(HERE/'protocol.json',protocol)
    print(json.dumps({k:v for k,v in protocol.items() if k not in ('fields','confirmation','design')},ensure_ascii=False),flush=True)
def training():
    rows=n.read(HERE/'train_spec.json');jobs=[]
    for j,r in enumerate(rows):
        jobs.extend((r['split'],a,r['scene']) for a in r['branches'])
        if j%17==0:jobs.append((r['split'],'control',r['scene']))
    engine.dispatch(jobs)
def smoke():
    import time
    while not (OLD/'validation_result.json').exists():
        time.sleep(5)
    rows=n.read(HERE/'train_spec.json');cases=[]
    for arm in ARMS[1:]:
        r=next(r for r in rows if arm in r['branches'] and r['seed'] not in [c[0]['seed'] for c in cases])
        cases.append((r,arm))
    jobs=[(r['split'],a,r['scene']) for r,a in cases]
    engine.dispatch(jobs)
    for r,a in cases:
        ap,ep=native(r['split'],a,r['scene']);ot=engine.frames(ap.with_name('trace.jsonl.gz'));bp=ROOT/r['path']
        bt=engine.frames(bp.with_name('trace.jsonl.gz'));orig=n.read(bp)['episode']
        assert all(ep[k]==orig[k] for k in ('sc2_seed','scenario_sha256','initial_state_sha256'))
        assert r['anchor']==ot[r['anchor']['step']-1]['tactic']['binding'],(r['seed'],r['anchor'],ot[r['anchor']['step']-1]['tactic'])
        assert factorial.first_change(bt,ot)==r['branches'][a]
    n.write(HERE/'smoke.json',dict(verified=jobs))
def native(s,a,i):
    return factorial.record(s,a,i)
def local(t,anchor,arm):
    i=anchor['step']-1
    h=anchor['helpers'][int(arm.startswith('backup'))];u=anchor['subject'];e=anchor['target']
    def hp(f,k):
        v=f['allies'].get(k)
        return None if v is None else round(v[2]+v[3],2)
    after=t[min(i+4,len(t)-1)]
    first_shot=None
    target_ready=None
    fire_first_interval=False
    fire_commands=[]
    for j in range(i,min(i+4,len(t)-1)):
        a,b=t[j]['allies'].get(h),t[j+1]['allies'].get(h)
        can=bool(a and reachable(t[j],h,e) and a[4]<=8)
        if can and target_ready is None:target_ready=t[j]['step']
        if a and b and b[4]>max(a[4]-8,0)+.5:
            if first_shot is None:first_shot=t[j]['step']
            if j==i:fire_first_interval=True
            fire_commands.append([t[j]['step'],t[j]['actions'][int(h[1:])]])
    j=i+int(arm.endswith('wait'));advance=None
    if j+1<len(t) and h in t[j]['allies'] and h in t[j+1]['allies'] and e in t[j]['visible_enemies']:
        q=t[j]['visible_enemies'][e][1]
        advance=round(math.dist(t[j]['allies'][h][1],q)-math.dist(t[j+1]['allies'][h][1],q),3)
    return dict(helper=h,subject=u,enemy=e,subject_hp_in=hp(t[i],u),subject_hp_four=hp(after,u),
                helper_hp_four=hp(after,h),helper_next_shot_decision=first_shot,
                opportunity_to_shoot_bound_enemy=target_ready,fire_under_first_command=fire_first_interval,
                helper_advance_during_bound_action=advance,fire_with_original_or_new_command=fire_commands)
def matrix():
    results=[]
    for i,r in enumerate(n.read(HERE/'train_spec.json')):
        p=ROOT/r['path'];bt=engine.frames(p.with_name('trace.jsonl.gz'));ep=n.read(p)['episode']
        labels={a:r['outcome'] for a in ARMS};details={}
        for a in list(r['branches'])+(['control'] if i%17==0 else []):
            ap,ae=native(r['split'],a,r['scene']);ot=engine.frames(ap.with_name('trace.jsonl.gz'))
            assert all(ep[k]==ae[k] for k in ('sc2_seed','scenario_sha256','initial_state_sha256'))
            diff=factorial.first_change(bt,ot);assert diff==r['branches'].get(a),(r['seed'],a,diff,r['branches'].get(a))
            frame=ot[r['anchor']['step']-1]
            assert frame['tactic']['binding']==r['anchor'],(r['seed'],a,frame['tactic'],r['anchor'])
            if a=='control':
                assert ep['outcome']==ae['outcome'] and ep['steps']==ae['steps'];continue
            labels[a]=ae['outcome']
            details[a]=dict(path=str(ap.relative_to(ROOT)),local=[local(t,r['anchor'],a) for t in (bt,ot)])
        results.append({**r,'outcomes':labels,'trials':details})
    return results
def fit():
    factorial.ARMS=ARMS;factorial.FIELDS=FIELDS
    rows=matrix();n.write(HERE/'matrix.json',rows)
    data=[r for r in rows if r['seed']!=271200033]
    tree=factorial.train(data);static=factorial.best(data)[1]['arm']
    fn=lambda t,r:choose(t,r['anchor']['features'])
    oof=[]
    for s in sorted({r['split'] for r in data}):
        tr=factorial.train([r for r in data if r['split']!=s])
        oof.extend((r['outcome']=='win',r['outcomes'][fn(tr,r)]=='win') for r in data if r['split']==s)
    n.write(HERE/'tree.json',tree)
    scores={a:factorial.performance(data,lambda _:a) for a in ARMS}
    new=[r['seed'] for r in rows if r['earlier_window_only'] and r['outcome']=='loss' and 'win' in r['outcomes'].values()]
    n.write(HERE/'training_result.json',dict(tree_fit=factorial.performance(data,lambda r:fn(tree,r)),oof=factorial.metrics(oof),
            scores=scores,static=static,recovered_uncovered_24=new,opportunity_wins=sum(r['outcome']=='loss' and 'win' in r['outcomes'].values() for r in data)))
    register('learned');n.write(HERE/'validation_lock.json',dict(utc=n.utc(),static=static,model=n.sha(HERE/'tree.json'),
        arm_sha={a:n.sha(n.arm_path(a)) for a in [BASE,'learned',static]},panels={s:n.sha(n.manifest(s)) for s in VALS}))
    print(n.read(HERE/'training_result.json'),flush=True)
def validation():
    engine.validation()
def audit():
    lock=n.read(HERE/'validation_lock.json');assert n.sha(HERE/'tree.json')==lock['model'];tree=n.read(HERE/'tree.json')
    rows=[]
    for s in VALS:
        for i in range(1,41):
            bp,ep=native(s,BASE,i);bt=engine.frames(bp.with_name('trace.jsonl.gz'));b=first(bt)
            r=dict(split=s,scene=i,seed=ep['sc2_seed'],initial=ep['initial_state_sha256'],outcome=ep['outcome'],path=str(bp.relative_to(ROOT)),anchor=b,arms={})
            for a in ('learned',lock['static']):
                ap,ae=native(s,a,i);ot=engine.frames(ap.with_name('trace.jsonl.gz'));diff=factorial.first_change(bt,ot);assert all(ep[k]==ae[k] for k in ('sc2_seed','scenario_sha256','initial_state_sha256'))
                selected=choose(tree,b['features']) if b and a=='learned' else a
                if diff:
                    assert b and selected!='control'
                    step=b['step']+int(selected.endswith('wait'));pair=actual(bt[step-1],b,selected)
                    assert pair and diff==[step,*pair]
                else:assert ep['outcome']==ae['outcome']
                r['arms'][a]=dict(selected=selected,difference=diff,path=str(ap.relative_to(ROOT)),outcome=ae['outcome'])
            rows.append(r)
    prior=n.read(HERE.parent/'all_openings.json')+n.read(OLD/'validation_games.json')
    assert not {r['seed'] for r in rows}&{r['seed'] for r in prior}
    old={r['initial'] for r in prior}
    summary={'initial_overlap':[r['seed'] for r in rows if r['initial'] in old],'distinct':len({r['initial'] for r in rows})}
    for a in ('learned',lock['static']):
        m={}
        for s in ['all',*VALS]:
            group=[r for r in rows if s=='all' or r['split']==s]
            rec=factorial.metrics((r['outcome']=='win',r['arms'][a]['outcome']=='win') for r in group)
            m[s]=dict(**rec,opportunities=sum(r['anchor'] is not None for r in group),changed=sum(bool(r['arms'][a]['difference']) for r in group))
        summary[a]=m
    n.write(HERE/'validation_games.json',rows);n.write(HERE/'validation_result.json',summary)
    print(summary,flush=True)
    from early_report import main
    main()
if __name__=='__main__':
    {'init':init,'smoke':smoke,'train':training,'fit':fit,'validation':validation,'audit':audit}[sys.argv[1]]()
