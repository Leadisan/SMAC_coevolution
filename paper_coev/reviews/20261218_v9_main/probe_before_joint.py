"""Post hoc. Evaluate the old after-exploration checkpoints only on the V9 development splits."""
import argparse
from pathlib import Path
import torch
from paper_coev.coev_v9.stage1 import DIR,read,require,save_json,sha,assert_paired
from paper_coev.coev_v9.paired import run_eval,EXP,UNIT
from paper_coev.coev_v9.measure import DiagnosticRunner,admission

ROOT=Path(__file__).resolve().parent/'before_joint'
JOBS=DIR/'jobs'
def key(s,i):
    return f's{s}_'+('shared' if i==1 else 'full')+f'_r{i}'
def run(g):
    torch.set_num_threads(1)
    torch.cuda.set_device(g)
    work=[]
    for s in [2100,2200,2300]:
        for i in range(1,4):
            for split,tag in [(UNIT[i-1],f'_unit_new_{i}_new'),(UNIT[i-1],f'_unit_new_{i}_parent'),
                              (EXP,f'_probe_new_{i}'),(EXP,f'_probe_new_{i}_parent')]:
                work.append((key(s,i),split,tag))
    for name,split,tag in work[g::4]:
        j=read(JOBS/(name+tag)/'input.json')
        ck=read(JOBS/(name+'_explore')/'result.json')
        require(sha(ck['ckpt'])==ck['final_sha'] and j['panel']==split and j['kind']=='dev','receipt')
        r=run_eval(ROOT/(name+tag),'pre',split,j['program'],j['slots'],Path(ck['ckpt']),
              torch.device('cuda:'+str(g)),16,64+16*g,runner_cls=DiagnosticRunner,runner_kwargs=j['kwargs'])
        assert_paired(r,read(JOBS/(name+tag)/'result.json'))
        print(name,tag,flush=True)
def compare(a,b):
    assert_paired(a,b)
    c=[x-y for x,y in zip(a['outcomes'],b['outcomes'])]
    return dict(saved=c.count(1),lost=c.count(-1),net=sum(c))
def summarize():
    rows=[]
    for s in (2100,2200,2300):
        for i in (1,2,3):
            name=key(s,i)
            def pair(tag):
                pre=read(ROOT/(name+tag)/'pre.json')
                post=read(JOBS/(name+tag)/'result.json')
                assert_paired(pre,post)
                return pre,post
            a,b=pair(f'_probe_new_{i}')
            c,d=pair(f'_probe_new_{i}_parent')
            u,v=pair(f'_unit_new_{i}_new')
            w,z=pair(f'_unit_new_{i}_parent')
            row=dict(name=name,early=admission(u,w,f'new_{i}'),late=admission(v,z,f'new_{i}'),
                early_slot=compare(a,c),late_slot=compare(b,d),trial_change=compare(b,a),parent_change=compare(d,c))
            rows.append(row)
            print(name,[row[k]['success']-row[k]['parent_success'] for k in ['early','late']],
                  [row[k]['net'] for k in ['early_slot','late_slot','trial_change','parent_change']])
    save_json(ROOT/'results.json',rows)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('gpu',type=int,nargs='?')
    arg=p.parse_args()
    if arg.gpu is None:summarize()
    else:run(arg.gpu)
