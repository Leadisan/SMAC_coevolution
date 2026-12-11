"""One-shot timing on both 64-scene development cohorts. Never selects on outcomes."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
ROOT=STUDY.parents[1]
NATIVE=ROOT/'SMAC_skills/sc2_skill_adapter/.venv/bin/python'
COURSE=STUDY/'data/policy_dev'
EVAL=STUDY/'evaluation'
OUT=HERE/'first-full'
PLANS={2:'fit_distance',3:'glm_distance'}
def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(f'{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n'); tmp.replace(path)
def relative(path):return str(path.relative_to(STUDY))
def receipt(path,trace,episode,hash_,style):
    return dict(trace=relative(trace),trace_sha=hash_,receipt=relative(path),receipt_sha=sha(path),style=style,
        replay_sha=episode['replay_sha256'],seed=episode['sc2_seed'],initial=episode['initial_state_sha256'],
        scenario_sha=episode['scenario_sha256'],outcome=episode['outcome'],steps=episode['steps'])
def trace(ref):
    path=STUDY/ref['trace']
    assert sha(path)==ref['trace_sha'] and sha(STUDY/ref['receipt'])==ref['receipt_sha']
    with gzip.open(path,'rt') as stream:
        rows=json.load(stream) if ref['style']=='array' else [json.loads(x) for x in stream]
    assert len(rows)==ref['steps'] and rows[-1]['terminated']
    return rows
def get_ref(cohort,i,plan):
    if cohort=='course':
        arm=PLANS[plan] if plan else 'P0'
        folder=COURSE/'games'/f'{i:03d}'/arm; path=folder/'receipt.json'; info=read(path); ep=info['episode']
        assert info['arm']==arm and info['scene']==i and info['freeze_sha256']==sha(COURSE/'freeze.json')
        return receipt(path,folder/'trace.json.gz',ep,info['trace_sha256'],'array')
    arm='K1_Pr' if plan else 'K1_P0'
    root=EVAL/'rounds'/f'{plan:03d}' if plan else EVAL/'reference'
    folder=root/'games/development'/arm/f'{i:03d}'; completion=read(folder/'completed.json')
    source=folder/f"attempt-{completion['attempt']}"; path=source/'result.json'; info=read(path); ep=info['episode']
    assert info['arm']==arm and info['scene']==i and info['split']=='development' and sha(path)==completion['result_sha256']
    return receipt(path,source/'trajectory.jsonl.gz',ep,info['trajectory_sha256'],'lines')

def selected(row,clauses):
    if not row['timing_choice_eligible']:return False
    f=row['timing_features']
    return all(f[c['feature']] is not None and (f[c['feature']]>=c['threshold'] if c['op']=='ge'
               else f[c['feature']]<=c['threshold']) for c in clauses)

def cached(cohort,i,t):
    if cohort!='scheduler':return None
    for r in (1,2):
        home=HERE/'first-call'/f'r{r:03d}'/f'{i:03d}'
        p=home/'result.json'
        if not p.exists():continue
        info=read(p)
        if info['first_defer']==t:
            return receipt(p,home/'trajectory.jsonl.gz',info['episode'],info['trajectory_sha256'],'lines')
    return None

def prepare(cohort):
    assert cohort in ('scheduler','course')
    plans=read(COURSE/'plans.json')
    for r,key in PLANS.items():
        assert plans[key]==read(STUDY/'learning'/f'round_{r:03d}'/'policy.json')['clauses']
    m=read(COURSE/'manifest.json' if cohort=='course' else EVAL/'manifests/development.json')
    assert len(m['episodes'])==64
    cases=[];single_sources={}
    for i,scene in enumerate(m['episodes'],1):
        p=get_ref(cohort,i,0); bas=trace(p)
        assert (p['seed'],p['scenario_sha'])==(scene['sc2_seed'],scene['sha256'])
        for r,key in PLANS.items():
            many=get_ref(cohort,i,r);rr=trace(many)
            assert many['initial']==p['initial'] and many['scenario_sha']==p['scenario_sha']
            t=next((v['step'] for v in bas if selected(v,plans[key])),None)
            steps=[v['step'] for v in rr if v['timing_deferred']]
            assert t==(steps[0] if steps else None)
            id_=f'{i:03d}-{t:03d}' if t is not None else f'{i:03d}-none'
            row=dict(scene=i,seed=p['seed'],plan=r,anchor=t,id=id_,calls=steps,p0=p,repeated=many)
            cases.append(row)
            if t is None:single_sources[id_]=dict(usage='no_trigger',ref=p)
            elif len(steps)==1:single_sources[id_]=dict(usage='only_one_actual_trigger',ref=many)
            elif id_ not in single_sources:
                old=cached(cohort,i,t)
                if old:single_sources[id_]=dict(usage='previous_single_branch',ref=old)
    path=OUT/cohort/'protocol.json'; obj=dict(cohort=cohort,cases=cases,reuse=single_sources,
        manifest_sha=sha(COURSE/'manifest.json' if cohort=='course' else EVAL/'manifests/development.json'))
    if path.exists():assert read(path)==obj
    else:save(path,obj)
    return obj

def native_one(cohort,id_):
    from timing_runtime import TimingMatch,make_policy,CONTRACT
    sys.path.insert(0,str(ROOT/'artifacts/route_return_v2_20261119/evaluation'))
    from evaluate import previous_helpers
    prior=previous_helpers().prior
    p=read(OUT/cohort/'protocol.json')
    c=next(v for v in p['cases'] if v['id']==id_);assert c['anchor'] and c['id'] not in p['reuse']
    folder=OUT/cohort/'native'/c['id'];slot=1
    while (folder/f'run-{slot}').exists():slot+=1
    data=folder/f'run-{slot}';data.mkdir(parents=True)
    m=read(COURSE/'manifest.json' if cohort=='course' else EVAL/'manifests/development.json')
    cfg=m['episodes'][c['scene']-1];base=trace(c['p0']);rpts=trace(c['repeated'])
    match=TimingMatch(cfg,m['env_args'],data,read(CONTRACT),make_policy('K1',172),plan='injured',rng_seed=cfg['sc2_seed'],force_at=c['anchor'])
    assert match.initial_state_sha256==c['p0']['initial']
    second=c['calls'][1] if len(c['calls'])>1 else None
    try:
        tp=data/'trajectory.jsonl.gz'
        with gzip.open(tp,'xt') as target:
            while not match.done:
                row,_=match.step();t=row['step']
                assert not row['observation_errors'] and all(mask[a] for mask,a in zip(row['masks'],row['actions']))
                assert row['timing_deferred']==(t==c['anchor'])
                if t<=c['anchor']:
                    ref=base[t-1]
                    assert row['timing_state_before']==ref['timing_state_before'] and row['masks']==ref['masks']
                    assert row['base_actions']==ref['base_actions']
                    if t<c['anchor']:assert row['actions']==ref['actions']
                if second is None or t<=second:
                    ref=rpts[t-1]
                    assert row['timing_state_before']==ref['timing_state_before'] and row['masks']==ref['masks']
                    if t!=second:assert row['actions']==ref['actions'] and row['timing_state_after']==ref['timing_state_after']
                target.write(json.dumps(row,separators=(',',':'))+'\n')
        rep=data/'episode.SC2Replay'; ep=match.finish(rep); ar=prior.verify_replay(rep,ep['steps'])
        assert ep['complete'] and sha(rep)==ep['replay_sha256']==ar['replay_sha256']
    finally:match.close()
    result_file=data/'result.json'
    save(result_file,dict(episode=ep,archive=ar,anchor=c['anchor'],trace_sha=sha(tp)))
    save(folder/'receipt.json',receipt(result_file,tp,ep,sha(tp),'lines'))

def exec_one(args):
    cohort,id_=args; folder=OUT/cohort/'native'/id_; folder.mkdir(exist_ok=True,parents=True)
    if (folder/'receipt.json').exists():return
    log=folder/'process.log'
    for attempt in range(3):
        with log.open('a') as stream:
            child=subprocess.run([NATIVE,__file__,'one',cohort,id_],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
              env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
        if child.returncode==0:return
        tail=log.read_text()[-1600:]
        if not any(w in tail.lower() for w in ('nofreeport','websocket','connection','timed out')):break
    raise RuntimeError((cohort,id_,tail))

def divergence(a,b):
    for x,y in zip(a,b):
        assert x['masks']==y['masks'] and x['before_sha256']==y['before_sha256']
        if x['actions']!=y['actions']:return x['step']
    assert len(a)==len(b)
    return None

def verify_single(row,one,source):
    b=trace(row['p0']);many=trace(row['repeated']);s=trace(one)
    assert one['seed']==row['seed'] and one['scenario_sha']==row['p0']['scenario_sha'] and one['initial']==row['p0']['initial']
    assert [v['step'] for v in s if v['timing_deferred']]==([row['anchor']] if row['anchor'] else [])
    for x,y in zip(s,b):
        if row['anchor'] is not None and x['step']>row['anchor']:break
        assert x['timing_state_before']==y['timing_state_before'] and x['masks']==y['masks'] and x['base_actions']==y['base_actions']
    second=row['calls'][1] if len(row['calls'])>1 else None
    for x,y in zip(s,many):
        if second and x['step']>second:break
        assert x['timing_state_before']==y['timing_state_before'] and x['masks']==y['masks']
        if x['step']!=second:assert x['actions']==y['actions'] and x['timing_state_after']==y['timing_state_after']
    first_base=divergence(b,s); first_many=divergence(s,many)
    a=row['p0']['outcome'];c=one['outcome'];d=row['repeated']['outcome']
    if first_base is None:assert a==c
    if first_many is None:assert c==d
    if first_base is not None:assert row['anchor'] and first_base>=row['anchor']
    if first_many is not None:assert second and first_many>=second
    return dict(scene=row['scene'],seed=row['seed'],plan=row['plan'],anchor=row['anchor'],repeat_steps=row['calls'],
                p0=a,one=c,repeated=d,win_delta_first_vs_p0=int(c=='win')-int(a=='win'),
                win_delta_repeated_vs_first=int(d=='win')-int(c=='win'),first_joint_difference_one_vs_p0=first_base,
                first_joint_difference_repeated_vs_one=first_many,source=source,one_shot=one)

def summarize(cohort, protocol):
    rows=[]
    for c in protocol['cases']:
        reused=protocol['reuse'].get(c['id'])
        ref=reused['ref'] if reused else read(OUT/cohort/'native'/c['id']/'receipt.json')
        rows.append(verify_single(c,ref,reused['usage'] if reused else 'new_single_branch'))
    save(OUT/cohort/'scene_detail.json',rows)
    metrics={}
    for r in PLANS:
        sub=[x for x in rows if x['plan']==r];assert len(sub)==64
        f=lambda x:x['first_joint_difference_one_vs_p0']
        g=lambda x:x['first_joint_difference_repeated_vs_one']
        counts={}
        for new,old in (('one','p0'),('repeated','p0'),('repeated','one')):
            gains=[x['scene'] for x in sub if x[new]=='win' and x[old]!='win']
            losses=[x['scene'] for x in sub if x[new]!='win' and x[old]=='win']
            counts[f'{new}_vs_{old}']=dict(gains=gains,losses=losses,net=len(gains)-len(losses))
        metrics[str(r)]=dict(covered=len(sub),no_trigger=sum(x['anchor'] is None for x in sub),
            triggered=sum(x['anchor'] is not None for x in sub),multi_trigger=sum(len(x['repeat_steps'])>1 for x in sub),
            first_v_p0_changed=sum(f(x) is not None for x in sub),first_v_p0_changed_at_anchor=sum(f(x) is not None and f(x)==x['anchor'] for x in sub),
            repeated_v_first_changed=sum(g(x) is not None for x in sub),wins={k:sum(x[k]=='win' for x in sub) for k in ('p0','one','repeated')},
            counts=counts,sources=Counter(x['source'] for x in sub))
    save(OUT/cohort/'summary.json',metrics)
    return metrics

def batch():
    groups=('course','scheduler'); protocols={c:prepare(c) for c in groups}
    jobs=[(c,i) for c,doc in protocols.items() for i in sorted({v['id'] for v in doc['cases']}-set(doc['reuse']))]
    print('unique native one-shots',len(jobs),'eight workers',flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,_ in enumerate(pool.map(exec_one,jobs),1):
            if i%16==0:print(i,'/',len(jobs),flush=True)
    for c,doc in protocols.items():print(c,json.dumps(summarize(c,doc)),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='batch':batch()
    elif sys.argv[1]=='prepare':prepare(sys.argv[2])
    else:native_one(sys.argv[2],sys.argv[3])
