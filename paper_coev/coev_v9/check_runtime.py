"""Real same-weight substitution and 6v6 interface probes on non-test cases."""
import torch
from .stage1 import (DIR, BASE_NEURAL_SKILLS_V9, DisjointPortLedgerEnv, read, require, save_json, sha,
                     default_neural_kbase_program_v9, insert_trial_rule_into_program_v9, load_v9_policy,
                     Exclusions, build_fresh_panel, _next_ledger_dir, assert_paired)
from .paired import run_eval,Pool,verify
from .feedback import substitute
from .measure import DiagnosticRunner, opportunities, admission
from .skill_tasks_v9 import autonomous_qd_task_v9

def run():
    torch.set_num_threads(1)
    cpu=torch.device('cpu')
    root=DIR/'preflight/real'
    root.mkdir(exist_ok=True,parents=True)
    slots={s:i for i,s in enumerate(BASE_NEURAL_SKILLS_V9)}
    sid='sk_test_clone'
    task=autonomous_qd_task_v9(3,read(DIR/'stage1_kbase/primitives_eval/exp_prim_default.json'),slots)
    task['target_cells']=['spread_melee','compact_melee','compact_balanced','spread_balanced']
    src=DIR/'stage1_kbase/bc_init/v9_bc_init.pt'
    model=load_v9_policy(src,cpu)[0].eval()
    slots[sid]=6
    model.warm_copy_skill_slot(slots[task['parent_skill_id']],6)
    dest=root/'clone.pt'
    if not dest.exists():
        model.save(dest)
    prog=insert_trial_rule_into_program_v9(default_neural_kbase_program_v9(),sid,task)
    parent=substitute(prog,{sid:task['parent_skill_id']})
    a,b=[run_eval(root,label,'p0_audit_48',p,slots,dest,cpu,16,136,runner_cls=DiagnosticRunner,
        runner_kwargs=dict(task=task,eligibility=True)) for label,p in [('clone',prog),('parent',parent)]]
    assert_paired(a,b)
    gate=admission(a,b,sid)
    print('neutral',gate,flush=True)
    require(gate['eligible']>0 and not gate['changed'] and not gate['admitted'] and
            a['outcomes']==b['outcomes'],'clone substitution not neutral')
    ex=Exclusions.historical()
    path=root/'six.json'
    if not path.exists():
        save_json(path,build_fresh_panel(ex,'v9_interface_only',21980000,8,n_units=6))
    panel=read(path)
    vec=Pool(8,_next_ledger_dir(root,'six'),136,6)
    try:
        d=vec.waves(panel,DiagnosticRunner(prog,slots,model,8,cpu),'dev_eval')
        verify(d,panel,slots,'dev_eval')
    finally:
        vec.close()
    save_json(root/'six_eval.json',d)
    save_json(root/'check.json',dict(steps6=d['steps'],units6=d['n'],clone_sha=sha(dest),gate=gate,
              paired5=a['n'],feasibility=opportunities(task,a)))
    print('6v6 OK',d['n'],flush=True)

if __name__=='__main__':
    run()
