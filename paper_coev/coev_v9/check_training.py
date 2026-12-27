"""Out-of-study small SC2 test for the paired first-reset protocol."""
from pathlib import Path
import torch
from .stage1 import DIR, read, require, sha, save_json, insert_trial_rule_into_program_v9, BASE_ARCHETYPES
from .study import BASE, META, SLOTS
from .skill_tasks_v9 import autonomous_qd_task_v9
from . import worker

def check():
    root=DIR/'preflight/paired_training'
    torch.set_num_threads(1)
    torch.cuda.set_device(3)
    worker.ROUND_EXPLORE_STEPS=(3072,)
    ckpt=str(DIR/'stage1_kbase/bc_init/v9_bc_init.pt')
    sid='new_1'
    ev=read(DIR/'stage1_kbase/primitives_eval/exp_prim_default.json')
    rows=[]
    for i,cell in enumerate(['compact_balanced','spread_melee']):
        task=autonomous_qd_task_v9(3,ev,SLOTS)
        task.update(target_cells=[cell],active_phase='any')
        model=dict(ckpt=ckpt,ckpt_sha=sha(ckpt),slots=dict(SLOTS,new_1=6))
        meta=dict(META,new_1=dict(slot=6,task=task,archetype=task['behavior_archetype']))
        job=dict(kind='train',tag='preflight'+str(i),seed=2400,round=1,phase='explore',sid=sid,meta=meta,
                program=insert_trial_rule_into_program_v9(BASE,sid,task),**model)
        folder=root/cell
        if not (folder/'result.json').exists():
            worker.train(folder,job,136,torch.device('cuda:3'))
        rows.append(read(folder/'result.json'))
    require(rows[0]['initial_state_hashes']==rows[1]['initial_state_hashes'],'first start mismatch')
    require(rows[0]['reset_config_digests']!=rows[1]['reset_config_digests'],'no curriculum change')
    save_json(root/'check.json',dict(starts_matched=True,receipts=[dict(
        steps=x['total_native_steps'],updates=x['actor_updates'],trainable=x['trainable_agent_steps_total'],
        delta=x['trainable_max_delta'],drift=x['max_frozen_skill_drift']) for x in rows]))
    print(read(root/'check.json'))
if __name__=='__main__':
    check()
