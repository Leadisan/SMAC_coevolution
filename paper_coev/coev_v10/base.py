"""Independent starts with the locked Stage 1 learner, fresh native and PyTorch seeds."""
import argparse
from pathlib import Path
import torch
from paper_coev.coev_v9.stage1 import ( BASE_ARCHETYPES, BASE_NEURAL_SKILLS_V9, DisjointPortLedgerEnv,
                     _next_ledger_dir, atomic_micro_train_program_v9, default_neural_kbase_program_v9,
                     collect_primitive_demos_and_bc_v9, train_multi_skill_ppo_v9, sha, read, require, save_json)

from .common import STARTS, run_dir
from paper_coev.coev_v5.protocol_v5 import _identity

class ResetJournal:
    def __init__(self,c):
        self.c=c
        self.configs=[]
    def send(self,msg):
        if msg[0]=='reset':
            self.configs.append(_identity(msg[1]))
        self.c.send(msg)
    def __getattr__(self,key):
        return getattr(self.c,key)

def base(seed, port, device):
    require(seed in STARTS, 'seed not registered')
    run = run_dir(seed)
    slots = {s:i for i,s in enumerate(BASE_NEURAL_SKILLS_V9)}
    program = default_neural_kbase_program_v9()
    init = None
    for phase, n, offset in [('s1_bc_demo',20000,2000), ('s1a_atomic',180000,3000), ('s1b_coop',250000,4000)]:
        demo, atomic = offset == 2000, offset == 3000
        work = run / 'stage1_kbase' / ('bc_init' if demo else phase)
        receipt = work / ('bc_receipt.json' if demo else 'receipt.json')
        native = seed*10000 + offset
        if receipt.exists():
            rec = read(receipt)
        else:
            journal = _next_ledger_dir(run, phase)
            vec = DisjointPortLedgerEnv(8, journal, native, port_slot_offset=port)
            try:
                vec.parents=[ResetJournal(c) for c in vec.parents]
                if demo:
                    rec = collect_primitive_demos_and_bc_v9(vec, work, demo_steps=n, seed=native+11, device=device)
                else:
                    rec = train_multi_skill_ppo_v9(vec, init,
                        atomic_micro_train_program_v9() if atomic else program, slots,
                        list(BASE_NEURAL_SKILLS_V9[:4] if atomic else BASE_NEURAL_SKILLS_V9),
                        BASE_ARCHETYPES, work, "v10_"+phase, freeze_shared=False, total_env_steps=n,
                        rollout_len=128,chunk_len=16,ppo_epochs=5,warmup_critic_updates=6 if atomic else 2,
                        actor_lr=1.8e-4 if atomic else 1.2e-4,actor_lr_end=7e-5 if atomic else 3.5e-5,
                        critic_lr=5e-4 if atomic else 3.5e-4,critic_lr_end=1.8e-4 if atomic else 1e-4,
                        entropy_coef_start=.004 if atomic else .002,entropy_coef_end=.0018 if atomic else .0005,
                        kl_coef_start=0.,kl_coef_end=0.,shaping_scale=.04 if atomic else .06,seed=native+11,device=device)
                rec.update(resets=[x.configs for x in vec.parents],gpu=device.index,port=port,ledger=vec.counts(),journal=str(journal),native_seed=native,seed=native+11)
            finally:
                vec.close()
            save_json(receipt,rec)
        require(rec['ledger']['demo' if demo else 'skill_train']==n and sum(rec['ledger'].values())==n,phase)
        if not demo:
            require(rec['init_sha']==sha(init) and rec['total_native_steps']==n, 'parent/budget changed')
        init = Path(rec['v9_bc_ckpt' if demo else 'ckpt'])
        require(sha(init)==rec['v9_bc_sha' if demo else 'final_sha'], 'checkpoint changed')
    save_json(run / 'stage1_kbase/base_trained.json',dict(kbase_steps=450000,kbase_ckpt=str(init),
        kbase_sha=sha(init),skill_to_slot=slots,kbase_default_program=program))
    print('Base trained',seed,sha(init),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('seed',type=int)
    p.add_argument('port',type=int)
    p.add_argument('gpu',type=int)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_device(args.gpu)
    base(args.seed,args.port,torch.device(f'cuda:{args.gpu}'))
