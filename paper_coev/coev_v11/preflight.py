"""Disjoint non-study smoke using the archived V9 checkpoint."""
import sys
import torch
from paper_coev.coev_v10.preflight import MODEL
from paper_coev.coev_v9.stage1 import assert_paired
from paper_coev.coev_v9.paired import Pool,_next_ledger_dir,TracingScheduler,load_v9_policy
from .common import DIR,read,save_json,sha,require,BASE,SLOTS
from .train import train
from .eval import evaluate
from .panels import SMOKE,panel
from .contracts import uniform
from .policy import Option

def task(k):
    x=dict(roster='2s3z',layout='wide',duration=24,target='shared',
      reward=dict(progress=8,fire=4,protect=4,focus=3,trade=6))
    if k=='M':return dict(x,anchor='rear',wait=6,release='shooters',handover=2)
    return dict(x,trigger='contact',coverage='all')
def run(name,trial):
    torch.set_num_threads(1)
    dev=torch.device('cuda:'+str(trial+1))
    torch.cuda.set_device(dev)
    root=DIR/'preflight'/name
    root.mkdir(parents=True,exist_ok=True)
    offset=144+8*trial
    def bench(label,lib):
        job=dict(base=MODEL,kind='preflight',plan=uniform(lib),lib=lib,panel=SMOKE[0])
        r=evaluate(root/label,job,offset,dev,8)
        save_json(root/(label+'.json'),r)
        return r
    if not trial:
        lib={}
        for i,k in enumerate('MFR'):
            lib[k]=dict(task=task(k))
            job=dict(base=MODEL,lib=lib,kind='train',plan=uniform(lib),round=i+1,seed=3901,learner=k,tag='smoke_'+k)
            d=root/k
            d.mkdir(exist_ok=True)
            rec=train(d,job,offset,dev,preflight_steps=8192 if not i else 4096)
            save_json(d/'trained.json',rec)
            print(k,rec['stats'],flush=True)
            lib[k].update(rec['snapshots']['late'])
        result=bench('learned',lib)
        require(rec['stats']['parallel']>0 and rec['stats']['after_M']>0,'missing role interaction')
        save_json(root/'trained.json',dict(library=lib,wins=result['wins'],steps=rec['stats']))
    else:
        vec=Pool(8,_next_ledger_dir(root,'original'),offset)
        try:
            ref=vec.waves(panel(SMOKE[0]),TracingScheduler(BASE,SLOTS,load_v9_policy(MODEL['ckpt'],dev)[0].eval(),8,dev),'dev_eval')
        finally:vec.close()
        ck=root/'neutral.pt'
        torch.save(Option().state_dict(),ck)
        a=bench('plain',{})
        b=bench('neutral',{k:dict(task=task(k),ckpt=str(ck),sha=sha(ck)) for k in 'MFR'})
        for r in [a,b]:
            assert_paired(r,ref)
            for x,y in zip(r['episodes'],ref['episodes']):
                t=x['planner_telemetry']
                require(t['actions_sha256'][:16]==y['planner_telemetry']['actions_sha256'][:16] and
                    x['won']==y['won'] and t['final'] and len(t['snapshots'])==3,'parity')
        save_json(root/'passed.json',dict(parity=a['n'],n=a['wins']))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
