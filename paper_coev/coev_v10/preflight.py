"""Real non-study episodes using an archived controller as an ABI fixture."""
import sys
from pathlib import Path
import torch
from paper_coev.coev_v9.stage1 import _next_ledger_dir,assert_paired
from paper_coev.coev_v9.paired import Pool
from paper_coev.coev_v9.feedback import TracingScheduler
from paper_coev.coev_v9.policy_v9 import load_v9_policy
from .common import BASE,SLOTS,DIR,read,sha,require,save_json
from .contracts import EMPTY,WEIGHTS,overlay,parents,CELLS
from .panels import SMOKE,panel
from .eval import evaluate
from .policy import Option

BASEFILE=DIR.parent/'bicoskill_v9_1m_s2100/stage1_kbase/s1b_coop/model_final.pt'
MODEL=dict(ckpt=str(BASEFILE),sha=sha(BASEFILE))
TASK=dict(cells=list(CELLS),lead_guide='inherit',helper_guide='focus',event='contact',partners='nearest_two',
          target='reachable',duration=12,handover='finish',reward={k:2 for k in WEIGHTS},name='fixture')
def check(root,dev):
    ck=root/'neutral.pt'
    root.mkdir(parents=True,exist_ok=True)
    torch.save(Option().state_dict(),ck)
    lib={'r1':dict(task=TASK,ckpt=str(ck),sha=sha(ck))}
    prog=overlay(EMPTY,'r1',TASK)
    def bench(name,plan,split=SMOKE[0]):
        job=dict(base=MODEL,kind='preflight',plan=plan,lib=lib,panel=split)
        r=evaluate(root/name,job,128,dev,8)
        save_json(root/(name+'.json'),r)
        return r
    p=panel(SMOKE[0])
    vec=Pool(8,_next_ledger_dir(root,'original'),128)
    try:
        ref=vec.waves(p,TracingScheduler(BASE,SLOTS,load_v9_policy(BASEFILE,dev)[0].eval(),8,dev),'dev_eval')
    finally:
        vec.close()
    plain=bench('plain',EMPTY)
    a=bench('zero',prog)
    b=bench('parent',parents(prog))
    def same(x,y):
        assert_paired(x,y)
        for e,f in zip(x['episodes'],y['episodes']):
            require(e['planner_telemetry']['actions_sha256'][:16]==f['planner_telemetry']['actions_sha256'][:16]
                    and e['ep_len']==f['ep_len'] and e['won']==f['won'],'preflight drift')
        return len(x['episodes'])
    info=dict(baseline=same(plain,ref),clone=same(a,b),
              invocations=sum(e['planner_telemetry']['activations'].get('r1',0) for e in a['episodes']),
              six=bench('six',prog,SMOKE[1])['n'])
    require(info['invocations']>=20,'inadequate coverage')
    save_json(root/'passed.json',info)
    print(info)
if __name__=='__main__':
    torch.set_num_threads(1)
    check(DIR/'preflight'/sys.argv[1],torch.device('cuda:0'))
