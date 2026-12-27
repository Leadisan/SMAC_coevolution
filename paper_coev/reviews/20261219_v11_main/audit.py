"""Independent reconstruction from manifests, role logs and native receipts. No imports of study code."""
from collections import Counter,defaultdict
import sys
import subprocess
import itertools
from pathlib import Path
import hashlib
import csv
import json
import numpy as np
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'20261218_v10_main'))
from recheck import boot,signs,check_native,load,sha
RUN=OUT.parents[1]/'runs/bicoskill_v11_1m_s4100'
ARCH=RUN.parent/'bicoskill_v10_1m_s3100'
MAIN='blind_512'
TEST={MAIN:512,'matched_256':256}
CO=('precommit','base','r1')
SEEDS=tuple(map(str,range(4100,4900,100)))
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def audit_training(s):
    d=RUN/'seeds'/('s'+s)/'decisions'
    old=ARCH/'seeds'/('s'+str(int(s)-1000))/'stage1_kbase'
    model=load(old/'base_trained.json')
    assert sha(Path(model['kbase_ckpt']))==model['kbase_sha']
    for a,label,n in [('bc_init/bc_receipt','demo',20000),('s1a_atomic/receipt','skill_train',180000),('s1b_coop/receipt','skill_train',250000)]:
        b=load(old/(a+'.json'))
        assert check_native(dict(b,steps=b['ledger']),label,8)==n
    pre=load(d/'precommit.json')
    plans=load(d.parent/'plans.json')
    decisions={}
    starts={}
    for a in ['precommit','full']:
        spec=[]
        old_plan=None
        used=[]
        steps=450000
        for r,n in enumerate([183336,183336,183328],1):
            rec=load(d/f'{a}_r{r}_job.json')
            p=load(d/f'{a}_plan{r}.json')
            name=p['call']
            ans=load(RUN/'calls'/name/'accepted.json')['answer']
            assert ans==p['history']['replan']
            new={c:(x if x!='base' else '') for c,x in ans['deploy'].items()}
            assert new==p['history']['plan']
            if old_plan is None:old_plan=dict.fromkeys(new,'')
            assert p['history']['previous']==old_plan
            jj=rec['training']
            key=jj['learner']
            task=jj['lib'][key]['task']
            assert task['skill']==key==p['history']['skill']
            if a=='precommit' or r==1:assert pre[r-1]==task
            used.append(key)
            spec.append(task)
            prev={}
            for j in ('training','shadow'):
                x=rec[j]
                assert x['base']['sha']==model['kbase_sha'] and x['lib'][key]['task']==task
                for c,v in x['plan'].items():
                    assert key in v
                    expect=old_plan[c] if a=='full' and j=='training' else ''
                    assert v.replace(key,'')==expect
                root=RUN/'jobs'/x['tag']
                raw=load(root/'result.json')
                assert x==load(root/'job.json') and digest(x)==raw['job_sha']
                assert sha(root/'result.json')==load(root/'ok.json')['sha']
                assert check_native(raw,'skill_train',8)==n==raw['stats']['steps']
                assert raw['stats']['active']==raw['stats']['agents']>0 and raw['old_unchanged']
                signature=(raw['initial_net'],raw['first'])
                assert starts.setdefault(r,signature)==signature
                b=plans[a if j=='training' else ('replay' if a=='full' else a)]['lib'][key]
                assert sha(Path(b['ckpt']))==b['sha']==raw['snapshots']['late']['sha']
                if j=='training':steps+=n
            old_plan=new
        assert steps==1000000 and set(used)==set('MFR')
        assert plans[a]['plan']==old_plan
        decisions[a]=used
    assert load(d/'full_plan1.json')==load(d/'precommit_plan1.json')
    assert plans['full']['plan']==plans['replay']['plan']
    for k,v in plans.items():
        if k.startswith('keep_'):
            keep=k.split('_')[1]
            assert v['plan']=={c:''.join(b for b in z if b in keep) for c,z in plans['full']['plan'].items()}
    return plans,model['kbase_sha'],decisions

def audit():
    assert __debug__ and (RUN/'main.exit').read_text().strip()=='0'
    subprocess.run(['sha256sum','-c','--quiet',str(RUN/'base.sha256'),str(RUN/'study.sha256')],check=True,cwd=OUT.parents[2])
    lock=load(RUN/'test_lock.json')
    done=load(RUN/'tests_complete.json')
    r=load(RUN/'results.json')
    assert done['sha']==r['lock_sha']==sha(RUN/'test_lock.json')
    assert sha(RUN/'dev_audit.json')==lock['dev_sha'] and sha(RUN/'study.sha256')==lock['code_sha']
    assert done['n']==len(lock['jobs'])==len(r['tests'])
    catalog={s:audit_training(s) for s in SEEDS}
    cases={k:load(RUN/'panels'/(k+'.json'))['cases'] for k in TEST}
    starts={}
    data={}
    raw=0
    for job in lock['jobs']:
        tag=job['tag']
        root=RUN/'jobs'/tag
        assert job==load(root/'job.json')
        rr=load(root/'result.json')
        assert sha(root/'result.json')==r['tests'][tag]['sha']==load(root/'ok.json')['sha']
        q=job['panel']
        spec=cases[q]
        eps=rr['episodes']
        assert len(eps)==TEST[q]==rr['n'] and rr['wins']==sum(e['won'] for e in eps)
        assert check_native(rr,'test_eval',16)==sum(e['ep_len'] for e in eps)
        snapshot=[]
        items=[]
        for c,e in zip(spec,eps,strict=True):
            assert c['case_id']==e['case_id'] and c['seed']==e['seed'] and e['strict_restart'] and e['won'] in [0,1]
            t=e['planner_telemetry']
            assert t['total_episode_steps']==e['ep_len'] and t['total_alive_agent_steps']==sum(t['skill_step_counts'].values())
            assert t['final']['step']==e['ep_len']
            actual={k for k,v in t['skill_step_counts'].items() if k!='base' and v}
            deployed=set(job['plan'][t['opening_cell']])
            assert actual<=deployed and (not t['parallel_steps'] or {'F','R'}<=actual)
            snapshot.append([e['case_id'],e['seed'],e['initial_state_hash'],t['roster'],t['opening_cell']])
            items.append((e['won'],t['actions_sha256'],e['ep_len'],[t['skill_step_counts'].get(k,0) for k in 'MFR'],t['parallel_steps']))
        assert starts.setdefault(q,snapshot)==snapshot
        data[tag]=items
        raw+=len(eps)
    scores={}
    expected={}
    for p,count in TEST.items():
        ym=defaultdict(list)
        for s in SEEDS:
            plans,base,_=catalog[s]
            mapping=lock['index'][p][s]
            assert set(mapping)==(set(plans) if p==MAIN else {'full',*CO})
            for a,tag in mapping.items():
                j=load(RUN/'jobs'/tag/'job.json')
                assert str(j['seed'])==s and j['panel']==p and j['base']['sha']==base
                assert j['plan']==plans[a]['plan']
                assert j['lib']=={k:plans[a]['lib'][k] for k in set(''.join(j['plan'].values()))}
                ym[a].append([v[0] for v in data[tag]])
                assert sum(ym[a][-1])==r['panels'][p]['scores'][s][a]
                for i,(won,h,t,st,par) in enumerate(data[tag]):
                    cid,seed,fingerprint,roster,cell=starts[p][i]
                    expected[(p,s,a,cid)]=[seed,fingerprint,won,t,h,cell,roster,*st,par,tag]
        totals={k:int(np.sum(x)) for k,x in ym.items()}
        assert totals==r['panels'][p]['totals']
        effects={}
        for a in CO:
            x=np.asarray(ym['full'])-np.asarray(ym[a])
            ref=r['panels'][p]['stats'][a]
            ci=boot(x)
            assert np.allclose(ci,ref['ci95_pp'],atol=.00001)
            assert np.isclose(signs(x.sum(0).tolist()),ref['conditional_sign_flip_p'])
            assert np.isclose(signs(x.sum(1).tolist()),ref['seed_sign_p'])
            assert int((x>0).sum())==ref['saved'] and int((x<0).sum())==ref['lost']
            effects[a]=ref
        if p==MAIN:
            prior=0
            for i,k in enumerate(sorted(CO,key=lambda k:effects[k]['conditional_sign_flip_p'])):
                prior=max(prior,min(1,(3-i)*effects[k]['conditional_sign_flip_p']))
                assert np.isclose(effects[k]['holm_p'],prior)
        scores[p]=dict(totals=totals,effects=effects)
    logical=len(expected)
    with (RUN/'paired.csv').open() as f:
        for c in csv.DictReader(f):
            key=tuple(c[k] for k in ['panel','seed','arm','case'])
            assert list(map(str,expected.pop(key)))==[c[k] for k in ['sc2_seed','hash','won','length','actions','cell','roster','M','F','R','parallel_FR','job']]
    assert not expected
    out=dict(jobs=len(data),raw=raw,logical=logical,panels=scores,
        hashes={k:sha(RUN/k) for k in ['paired.csv','results.json','test_lock.json','dev_audit.json','V11_REPORT.md']})
    (OUT/'rechecked.json').write_text(json.dumps(out,indent=2)+'\n')
    print('verified',len(data),'physical jobs',raw,'raw episodes',logical,'logical rows',flush=True)
if __name__=='__main__':audit()
