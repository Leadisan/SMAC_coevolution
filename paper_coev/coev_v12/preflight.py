"""Native integration fixtures. No fixture decisions or outcomes enter the study."""
import sys
import torch
from paper_coev.coev_v10.preflight import MODEL
from paper_coev.coev_v9.stage1 import assert_paired
from paper_coev.coev_v9.paired import Pool,_next_ledger_dir,TracingScheduler,load_v9_policy
from .common import DIR,read,exact,sha,require,BASE,SLOTS,digest
from .train import train
from .eval import evaluate
from .panels import SMOKE,panel
from .contracts import CREDIT,overlay
from .policy import Option
from .archive import validate_archive
from .evidence import pairs,diagnosis
from .atlas import catalog,retrieve
from .upper import task_schema
from jsonschema import Draft202012Validator

def task(i):
    q=dict(when=[dict(x='type',op='=' if i!=2 else '!=',v=1)] if i!=1 else [],
           until=[],limit=5,rank='hp',high=True,duration=5 if i==1 else 18,latch=False,
           once=True,anchor=('rear','goal','healthy')[i-1],target='shared')
    return dict(name='test fixture',feedback='synthetic',gap='test fixture',falsifier='test fixture',handoff='test fixture',
        sample=dict(layout='any',stalker=-1,zealot=-1,colossus=-1),metric='readiness',
        reward={k:4 for k in CREDIT},rules=[q])

def run(name,trial):
    torch.set_num_threads(1)
    dev=torch.device('cuda:'+str(trial))
    torch.cuda.set_device(dev)
    root=DIR/'preflight'/name
    root.mkdir(parents=True,exist_ok=True)
    offset=trial*8
    plan=[]
    def bench(label,lib):
        job=dict(base=MODEL,kind='preflight',plan=plan,lib=lib,panel=SMOKE[0])
        r=evaluate(root/label,job,offset,dev,8)
        exact(root/(label+'.json'),r)
        return r
    if trial==0:
        lib={}
        training={}
        for i in range(1,4):
            k=str(i)
            t=task(i)
            Draft202012Validator(task_schema()).validate(t)
            lib[k]=dict(task=t)
            plan=overlay(plan,k,t)
            job=dict(base=MODEL,lib=lib,kind='train',plan=plan,round=i,seed=5001,learner=k,tag='smoke_'+k)
            d=root/k
            d.mkdir(exist_ok=True)
            rec=train(d,job,offset,dev,preflight_steps=2048)
            validate_archive(rec,True)
            require(not rec['inactive'] and rec['stats']['updates']>0,'smoke did not learn')
            training['train'+k]=rec
            exact(d/'trained.json',rec)
            print(k,rec['stats'],flush=True)
            lib[k].update(rec['snapshots']['late'])
        result=bench('learned',lib)
        require(rec['stats']['parallel']>0,'missing parallel roles')
        data={'new':result}
        index=catalog(data,training)
        requests=[dict(source=n,index=l-1) for n,l in index['lengths'].items()]
        examples=retrieve(data,training,requests)
        exact(root/'trained.json',dict(library=lib,wins=result['wins'],steps=rec['stats'],index=digest(index),trace=digest(examples)))
    elif trial==1:
        vec=Pool(8,_next_ledger_dir(root,'original'),offset)
        try:
            ref=vec.waves(panel(SMOKE[0]),TracingScheduler(BASE,SLOTS,load_v9_policy(MODEL['ckpt'],dev)[0].eval(),8,dev),'dev_eval')
        finally:vec.close()
        ck=root/'neutral.pt'
        torch.save(Option().state_dict(),ck)
        a=bench('plain',{})
        lib={}
        for i in range(1,4):
            lib[str(i)]=dict(task=task(i),ckpt=str(ck),sha=sha(ck))
            plan=overlay(plan,str(i),task(i))
        b=bench('neutral',lib)
        for r in [a,b]:
            assert_paired(r,ref)
            for x,y in zip(r['episodes'],ref['episodes']):
                t=x['planner_telemetry']
                require(t['actions_sha256'][:16]==y['planner_telemetry']['actions_sha256'][:16] and
                    x['won']==y['won'] and t['final'] and len(t['trace'])==x['ep_len']+1,'neutral parity')
        exact(root/'passed.json',dict(parity=a['n'],n=a['wins'],evidence=digest([pairs(b,a),diagnosis(a)])))
    else:raise ValueError('bad trial')
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
