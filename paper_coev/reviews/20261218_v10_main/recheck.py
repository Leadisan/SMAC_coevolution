"""Independent audit of completed V10 artifacts. No imports from the experiment."""
import csv
import hashlib
import json
import math
import subprocess
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parent
COEV=OUT.parents[1]
RUN=COEV/'runs'/'bicoskill_v10_1m_s3100'
MAIN='blind_600'
S=tuple(str(i) for i in range(3100,3900,100))
TASKS=('r1','r2','r3')
CO=('precommit','full_parent')
ARMS=('full',*CO,'precommit_parent','base','r1','r2','replay','without_r1','without_r2','without_r3')
TEST={MAIN:600,'fresh_192':192,'roster_150':150,'surrounded_150':150,'scale6_150':150}
def load(f): return json.loads(f.read_text(encoding='utf-8'))
def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()

def signs(numbers):
    # Convolve distributions of independent sign counts for each distinct magnitude.
    freq=Counter(map(abs,numbers))
    dist={0:1}
    for weight,count in freq.items():
        if not weight:continue
        nxt=Counter()
        for heads in range(count+1):
            multiplicity=math.comb(count,heads)
            for z,k in dist.items():
                nxt[z+(2*heads-count)*weight]+=multiplicity*k
        dist=nxt
    return sum(v for z,v in dist.items() if abs(z)>=abs(sum(numbers)))/sum(dist.values())

def boot(diff):
    # Reproduce the registered draws, summing selected rows before the column draw.
    rng=np.random.default_rng(20261218)
    x=np.asarray(diff,dtype=np.int16)
    s,n=x.shape
    out=[]
    for _ in range(100):
        pick=rng.integers(s,size=(500,s))
        openings=rng.integers(n,size=(500,n))
        d=x[pick].sum(axis=1)
        selected=np.take_along_axis(d,openings,axis=1)
        out.extend(selected.sum(1)/(s*n)*100)
    return np.quantile(out,[.025,.975]).round(5).tolist()

def check_native(r,col,n):
    files=list(Path(r['journal']).glob('worker_*.steps'))
    assert len(files)==n
    amount=0
    token=(col+' ok\n').encode('ascii')
    for f in files:
        data=f.read_bytes()
        cnt=data.count(token)
        assert cnt*len(token)==len(data)
        amount+=cnt
    assert amount==sum(r['steps'].values())==r['steps'][col]
    return amount

def verify_seed(s,lock):
    path=RUN/'seeds'/('s'+s)
    plans=load(path/'plans.json')
    assert set(plans)==set(ARMS)
    assert (path/'stage1.exit').read_text().strip()=='0'
    base=load(path/'stage1_kbase/base_trained.json')
    assert sha(Path(base['kbase_ckpt']))==base['kbase_sha']
    for name,tok,n in [('bc_init/bc_receipt','demo',20000),('s1a_atomic/receipt','skill_train',180000),('s1b_coop/receipt','skill_train',250000)]:
        b=load(path/'stage1_kbase'/(name+'.json'))
        assert check_native(dict(b,steps=b['ledger']),tok,8)==n
    folder=path/'decisions'
    starts={}
    audit={}
    for arm in ('full','precommit'):
        p=deepcopy(plans[arm])
        for l in p['plan']['layers']:
            if l['use']=='learned':
                card=load(folder/(arm+'_'+l['skill']+'_card.json'))
                assert card['card']['admitted']
            l['use']='parent'
        assert p==plans[arm+'_parent']
        for i,k in enumerate(TASKS):
            j=load(folder/(arm+'_'+k+'_job.json'))
            assert j['training']['lib'][k]['task']==j['shadow']['lib'][k]['task']
            if arm=='precommit' or not i:assert j['training']==j['shadow']
            if i==0:assert j==load(folder/'precommit_r1_job.json')
            for which,job in j.items():
                root=RUN/'jobs'/job['tag']
                r=load(root/'result.json')
                assert r['old_unchanged'] and load(root/'job.json')==job
                assert job['base']['sha']==base['kbase_sha']
                init=(r['first'],r['initial_net'])
                assert starts.setdefault(i,init)==init
                assert check_native(r,'skill_train',8)==[183336,183336,183328][i]==r['stats']['steps']
                if which=='training':audit[arm+'_'+k]=r['stats']
                if arm=='full':
                    variant=plans['full' if which=='training' else 'replay']['lib'][k]
                    version=load(folder/('full_'+k+'_card.json'))['card']['chosen']
                    assert variant['sha']==r['snapshots'][version]['sha']==sha(Path(variant['ckpt']))
    assert plans['full']['plan']==plans['replay']['plan']
    for k in TASKS:
        p=deepcopy(plans['full'])
        for l in p['plan']['layers']:
            if l['skill']==k:l['use']='parent'
        assert p==plans['without_'+k]
    for panel in TEST:
        for name,tag in lock['index'][panel][s].items():
            job=load(RUN/'jobs'/tag/'job.json')
            p=plans[name]
            assert job['panel']==panel and job['kind']=='test' and str(job['seed'])==s
            assert job['plan']==p['plan'] and job['base']['sha']==base['kbase_sha']
            for l in p['plan']['layers']:
                k=l['skill']
                rec=job['lib'][k]
                assert rec['task']==p['lib'][k]['task']
                if l['use']=='learned':assert rec['sha']==p['lib'][k]['sha']==sha(Path(rec['ckpt']))
                else:assert 'ckpt' not in rec
    return audit

def row(ep,tag):
    assert ep['strict_restart'] is True and ep['won'] in (0,1)
    t=ep['planner_telemetry']
    assert t['total_episode_steps']==ep['ep_len'] and t['total_alive_agent_steps']==sum(t['skill_step_counts'].values())
    use=[t['skill_step_counts'].get(k,0) for k in TASKS]
    return (ep['seed'],ep['initial_state_hash'],ep['won'],ep['ep_len'],t['actions_sha256'],
            int(t['wide']),int(t['giant']),*use,tag)

def compare(a,b):
    diff=[x[2]-y[2] for x,y in zip(a,b,strict=True)]
    return dict(saved=diff.count(1),lost=diff.count(-1),net=sum(diff),
                changed=sum(x[4]!=y[4] for x,y in zip(a,b)),activated=sum(any(x[7:10]) for x in a))

def main():
    if not __debug__:raise RuntimeError('Requires Python assertions')
    if (RUN/'main.exit').read_text().strip()!='0':raise SystemExit('Waiting for clean exit')
    subprocess.run(['sha256sum','-c','--quiet',str(RUN/'base.sha256'),str(RUN/'study.sha256')],check=True,cwd=COEV.parent)
    lock=load(RUN/'test_lock.json')
    result=load(RUN/'results.json')
    done=load(RUN/'tests_complete.json')
    assert sha(RUN/'test_lock.json')==done['sha']==result['lock']
    assert lock['code_sha']==sha(RUN/'study.sha256') and lock['dev_sha']==sha(RUN/'dev_audit.json')
    assert set(lock['index'])==set(TEST)==set(result['panels'])
    training={s:verify_seed(s,lock) for s in S}
    jobs={j['tag']:j for j in lock['jobs']}
    assert set(jobs)==set(result['tests'])
    assert len(jobs)==len(lock['jobs'])==done['n']
    cached={}
    truth={}
    starts={}
    raw=0
    for tag,j in jobs.items():
        root=RUN/'jobs'/tag
        assert j==load(root/'job.json')
        assert sha(root/'result.json')==result['tests'][tag]['sha']==load(root/'ok.json')['sha']
        panel=j['panel']
        n=TEST[panel]
        manifest=load(RUN/'panels'/(panel+'.json'))
        r=load(root/'result.json')
        ep=r['episodes']
        assert len(ep)==n==r['n']
        assert manifest['sha256']==r['panel_sha256']==j['panel_hash']
        assert check_native(r,'test_eval',16)==sum(e['ep_len'] for e in ep)
        assert r['wins']==sum(e['won'] for e in ep)
        assert [(e['case_id'],e['seed']) for e in ep]==[(e['case_id'],e['seed']) for e in manifest['cases']]
        init=[(e['case_id'],e['seed'],e['initial_state_hash'],e['planner_telemetry']['wide'],e['planner_telemetry']['giant']) for e in ep]
        assert starts.setdefault(panel,init)==init
        assert len(set(e[0] for e in init))==n
        cached[tag]=[row(e,tag) for e in ep]
        raw+=n
    used=set()
    panels={}
    for panel,n in TEST.items():
        names=ARMS if panel==MAIN else ('full',*CO)
        res=result['panels'][panel]
        wins=Counter()
        contrasts=defaultdict(Counter)
        matrix=defaultdict(list)
        seed_details={}
        domains=defaultdict(Counter)
        assert set(lock['index'][panel])==set(S)
        for s in S:
            refs=lock['index'][panel][s]
            assert set(refs)==set(names)
            used.update(refs.values())
            tbl={arm:cached[tag] for arm,tag in refs.items()}
            seed_details[s]={}
            for arm,values in tbl.items():
                for (cid,*_),item in zip(starts[panel],values,strict=True):
                    k=panel,s,arm,cid
                    assert k not in truth
                    truth[k]=item
                    dom=('wide' if item[5] else 'tight')+('_giant' if item[6] else '_no_giant')
                    domains[dom][arm]+=item[2]
                w=sum(x[2] for x in values)
                assert res['scores'][s][arm]==w
                wins[arm]+=w
                if arm=='full':continue
                paired=compare(tbl['full'],values)
                assert all(res['paired'][s][arm][k]==v for k,v in paired.items())
                seed_details[s][arm]=paired
                contrasts[arm].update(paired)
                matrix[arm].append([x[2]-y[2] for x,y in zip(tbl['full'],values)])
            for arm in ('full','precommit'):
                if arm+'_parent' not in names:continue
                for x,y in zip(tbl[arm],tbl[arm+'_parent']):
                    assert not any(y[7:10])
                    if not any(x[7:10]):assert x[:7]==y[:7]
            if panel==MAIN:
                for k in TASKS:
                    for x,y in zip(tbl['full'],tbl['without_'+k]):
                        if not x[7+TASKS.index(k)]:assert x[:7]==y[:7]
        ps={}
        for arm in CO:
            d=matrix[arm]
            z=res['combined'][arm]
            nets=list(map(sum,d))
            assert nets==z['seed_net'] and z['positive']==sum(x>0 for x in nets)
            assert math.isclose(signs(nets),z['seed_sign_p'])
            ps[arm]=signs(list(map(sum,zip(*d))))
            assert math.isclose(ps[arm],z['conditional_sign_flip_p'])
            assert boot(d)==z['ci95_pp']
        for arm,p in ps.items():
            assert math.isclose(min(1,max(2*min(ps.values()),p)),res['combined'][arm]['holm_p'])
        panels[panel]=dict(total=n*8,wins=wins,paired=contrasts,seeds=seed_details,p=ps,domains=domains)
    assert used==set(jobs) and len(truth)==68208
    unseen=set(truth)
    with (RUN/'paired.csv').open(encoding='utf8') as f:
        for r in csv.DictReader(f):
            k=tuple(r[q] for q in ('panel','seed','arm','case'))
            unseen.remove(k)
            assert truth[k]==(int(r['sc2_seed']),r['hash'],int(r['won']),int(r['length']),r['actions'],
                    int(r['wide']),int(r['giant']),int(r['r1']),int(r['r2']),int(r['r3']),r['job'])
    assert not unseen
    v=panels[MAIN]['wins']
    decomposition=dict(parent_gap=v['full_parent']-v['precommit_parent'],full_increment=v['full']-v['full_parent'],
                       precommit_increment=v['precommit']-v['precommit_parent'])
    out=dict(rows=len(truth),physical=raw,training=training,panels=panels,decomposition=decomposition,
             hashes={k:sha(RUN/k) for k in ('paired.csv','test_lock.json','results.json','study.sha256')})
    (OUT/'rechecked.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
    print('Checked',len(truth),raw,v,decomposition)

if __name__=='__main__':main()
