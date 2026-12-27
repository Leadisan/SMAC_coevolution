"""Native integration fixtures. No fixture decisions or outcomes enter the study."""
import sys
from collections import Counter
import torch
from paper_coev.coev_v11 import arena as original
from paper_coev.coev_v9.stage1 import assert_paired
from paper_coev.coev_v9.paired import Pool,_next_ledger_dir,TracingScheduler,load_v9_policy
from . import legacy, routing, viability
from .common import DIR,read,exact,sha,require,BASE,SLOTS,digest
from .jobs import budget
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
    model=read(legacy.inputs(7100)[0])['training']['base']
    require(model['ckpt'].endswith('s3100/stage1_kbase/s1b_coop/model_final.pt')
            and sha(model['ckpt'])==model['sha'],'incorrect common fixture')
    def ledger(receipt):
        require(budget(receipt['journal'],8)==Counter(receipt['steps']),'fixture ledger')
    def bench(label,lib):
        job=dict(base=model,kind='preflight',plan=plan,lib=lib,panel=SMOKE[0])
        r=evaluate(root/label,job,offset,dev,8)
        ledger(r)
        exact(root/(label+'.json'),r)
        return r
    def reference(label,runner):
        journal=_next_ledger_dir(root,label)
        vec=Pool(8,journal,offset)
        try:
            ref=vec.waves(panel(SMOKE[0]),runner,'dev_eval')
        finally:
            vec.close()
        ref.update(journal=str(journal),base=model)
        ledger(ref)
        exact(root/(label+'.json'),ref)
        return ref
    if trial==0:
        lib,plan=legacy.initial(7100)
        training={}
        for i,phase in ((2,'pilot'),(2,'finish'),(3,'pilot')):
            k=str(i)
            label='train'+k+'_'+phase
            if phase=='pilot':
                t=task(i)
                Draft202012Validator(task_schema()).validate(t)
                lib[k]=dict(task=t)
                plan=overlay(plan,k,t)
            job=dict(base=model,lib=lib,kind='train',plan=plan,round=i,seed=5001,
                     learner=k,tag='smoke_'+label,phase=phase)
            d=root/label
            d.mkdir(exist_ok=True)
            exact(d/'job.json',job)
            rec=train(d,job,offset,dev,preflight_steps=2048)
            ledger(rec)
            validate_archive(rec,True)
            require(not rec['inactive'] and rec['stats']['updates']>0 and rec['old_unchanged'],'smoke did not learn')
            if phase=='finish':
                pilot=training['train2_pilot']
                require(rec['initial_net']==pilot['final_net'] and rec['prior_steps']==2048
                        and rec['warm_sha']==pilot['snapshots']['late']['sha'],'lost pilot actor')
            training[label]=rec
            exact(d/'trained.json',rec)
            print(label,rec['stats'],flush=True)
            lib[k].update(rec['snapshots']['late'])
            # Fixed diagnostic tree for exercise of frozen teammate routing during
            # the third pilot. No fitting or reuse of this fixture in the study.
            if phase=='finish':
                lib[k]['router']=dict(feature='diameter',cut=6.,left=dict(mode='single'),
                                      right=dict(mode='delay_single'))
        lib['3']['router']=dict(mode='focus')
        result=bench('learned',lib)
        require(rec['stats']['parallel']>0 and rec['stats'].get('parallel_2',0)>0
                and training['train2_pilot']['stats'].get('parallel_1',0)>0,'missing parallel roles')
        data={'new':result}
        replay=viability.measure(result,plan,lib)
        decisions=Counter()
        for episode in result['episodes']:
            seen=set()
            for f in episode['planner_telemetry']['trace']:
                for actor,record in f['meta'].get('routing',{}).items():
                    require(actor not in seen and record['at']==f['step']
                            and record['mode']==routing.choose(lib[actor]['router'],record['features']),
                            'router decision inconsistency')
                    seen.add(actor)
                    decisions[actor]+=1
                require(f['roles'].count('2')<=1,'single-owner routing')
        for actor in ('2','3'):
            steps=sum(e['planner_telemetry']['skill_step_counts'].get(actor,0) for e in result['episodes'])
            require(decisions[actor]>0 and steps==replay['skills'][actor]['agent_steps']>0,
                    'native and replay assignment differ')
        index=catalog(data,training)
        requests=[dict(source=n,index=l-1) for n,l in index['lengths'].items()]
        examples=retrieve(data,training,requests)
        exact(root/'trained.json',dict(library=lib,wins=result['wins'],steps=rec['stats'],index=digest(index),
              trace=digest(examples),segments={k:digest(x) for k,x in training.items()},
              decisions=dict(decisions),replay=replay))
    elif trial==1:
        ref=reference('original',TracingScheduler(BASE,SLOTS,load_v9_policy(model['ckpt'],dev)[0].eval(),8,dev))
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
        old_lib,old_plan=legacy.reference(7100)
        initial,actors=original.load_actors(model,old_lib,dev)
        old=reference('v11',original.Engine(old_plan,old_lib,initial,actors,8,dev))
        lib,plan=legacy.initial(7100)
        now=bench('inherited',lib)
        assert_paired(now,old)
        active=0
        for x,y in zip(now['episodes'],old['episodes'],strict=True):
            t,u=x['planner_telemetry'],y['planner_telemetry']
            n=t['skill_step_counts'].get('1',0)
            active+=int(n>0)
            require(n==u['skill_step_counts'].get('M',0) and x['won']==y['won'] and x['ep_len']==y['ep_len']
                    and len(t['actions_sha256'])==64 and t['actions_sha256']==u['actions_sha256'],
                    'opening fixture mismatch on '+x['case_id'])
        require(active>0 and now['n']==old['n']==48,'insufficient opening fixture')
        exact(root/'passed.json',dict(parity=a['n'],n=a['wins'],evidence=digest([pairs(b,a),diagnosis(a)]),
              warm_parity=now['n'],warm_active=active,warm_evidence=digest([now,old])))
    else:raise ValueError('bad trial')
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
