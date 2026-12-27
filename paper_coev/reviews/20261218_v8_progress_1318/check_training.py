"""Read completed K_base artifacts and development progress. No training or blind evaluation."""
from pathlib import Path
from collections import Counter
import json, time, hashlib
import torch
from paper_coev.coev_v5.ledger_env import read_journal
from paper_coev.coev_v8.primitives_v8 import BASE_NEURAL_SKILLS_V8 as SK
torch.set_num_threads(1)
D=Path(__file__).resolve().parent
root=D.parents[2]
R=root/'paper_coev/runs/bicoskill_v8_1m_s2000'
S=R/'stage1_kbase'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run():
    out={}
    bc=read(S/'bc_init/bc_receipt.json')
    for key in ('gen','v8'):assert sha(bc[key+'_bc_ckpt'])==bc[key+'_bc_sha']
    last=bc['v8_bc_sha']
    steps=0
    for ledger,stage in [('s1_bc_demo_r1','bc_init'),('s1a_atomic_r4','s1a_atomic'),('s1b_coop_r2','s1b_coop')]:
        rec=bc if stage=='bc_init' else read(S/stage/'receipt.json')
        ckpt=rec.get('ckpt',rec.get('v8_bc_ckpt'))
        files=list((R/'ledgers'/ledger).glob('worker_*.steps'))
        counts=sum((read_journal(p) for p in files),Counter())
        assert len(files)==24 and counts==Counter(rec['ledger'])
        assert sum(counts.values())==rec.get('total_native_steps',rec.get('demo_steps'))
        steps+=sum(counts.values())
        weights=torch.load(ckpt,weights_only=True,map_location='cpu')['state_dict']
        assert all(torch.isfinite(v).all() for v in weights.values() if torch.is_floating_point(v))
        row=dict(workers=len(files),ledger=ledger,counts=counts,sha256=sha(ckpt),finite=True)
        if stage!='bc_init':
            assert rec['init_sha']==last and sha(ckpt)==rec['final_sha']
            last=rec['final_sha']
            per={}
            for i,name in enumerate(SK):
                keys=[k for k in weights if k.startswith(f'skill_adapters.{i}.')]
                delta=max((weights[k]-prev[k]).abs().max().item() for k in keys)
                per[name]=dict(agent_steps=rec['skill_steps_total'][name],max_adapter_delta=delta)
            assert sum(v['agent_steps'] for v in per.values())==rec['trainable_agent_steps_total']
            row.update(per_skill=per,actor_updates=rec['actor_updates'],parallel_rate=rec['parallel_group_rate'],
                        last_report=rec['history'][-1],slots_with_changed_adapter=sum(a['max_adapter_delta']>0 for a in per.values()))
        prev=weights
        out[stage]=row
    out.update(total=steps,p0_execution_audit=read(S/'p0_audit.json') if (S/'p0_audit.json').exists() else None,
        time=time.strftime('%F %T %z'),stage1_ready=(S/'state.json').exists(),kbase_evals=[p.name for p in (S/'kbase_eval').glob('*.json')],
        last_gen_line=(R/'track_gen.log').read_text().splitlines()[-1], decisions=[p.name for p in (R/'decisions').glob('*.json')],
        track_coev_started=(R/'track_coev').exists(),llm_receipts=[str(p.relative_to(R)) for p in (R/'calls').glob('*/accepted.json')])
    out['development_ok_lines_by_attempt_including_restarts']={p.name:sum(f.read_bytes().count(b' ok\n') for f in p.glob('worker_*.steps')) for p in sorted((R/'ledgers').glob('s1*')) if p.name.startswith(('s1a_','s1b_','s1_bc_'))}
    (D/'snapshot.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in out.items() if not k.startswith('s1') and k!='bc_init'},ensure_ascii=False))
    for k in ('s1a_atomic','s1b_coop'):
        print(k,out[k]['slots_with_changed_adapter'],out[k]['last_report'],out[k]['per_skill'])
if __name__=='__main__': run()

