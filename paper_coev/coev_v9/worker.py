"""One pinned V9 training segment or one deterministic paired evaluation."""
import argparse
from pathlib import Path
import torch
from paper_coev.vec_env import SMACv2EpisodeFactory
from paper_coev.coev_v5.protocol_v5 import _identity
from .stage1 import (DIR, DisjointPortLedgerEnv, _next_ledger_dir, train_multi_skill_ppo_v9, require,
                     read, save_json, sha, digest, ROUND_EXPLORE_STEPS, ROUND_HANDOVER_STEPS)
from .measure import DiagnosticRunner
from .paired import run_eval, DEV, TEST, PRETEST

class CommonStart:
    """Pin first roster/positions to pair each SMAC worker's reward normalization across arms."""
    def __init__(self,channel,seed):
        self.channel=channel
        self.start=SMACv2EpisodeFactory('protoss','in_dist',5,seed).next_spec()
        self.identities=[]
        self.first_state=None
        self.resetting=False

    def send(self,msg):
        if msg[0]=='reset':
            sp=msg[1] if self.identities else self.start
            self.identities.append(_identity(sp))
            self.resetting=True
            msg=('reset',sp)
        self.channel.send(msg)

    def recv(self):
        data=self.channel.recv()
        if self.resetting:
            if not self.first_state:
                self.first_state=data[3]['initial_state_hash']
            self.resetting=False
        return data

    def __getattr__(self,k):
        return getattr(self.channel,k)

def train(root,job,port,device):
    sid=job['sid']
    r=job['round']
    explore=job['phase']=='explore'
    require(job['phase'] in ('explore','joint') and r in (1,2,3),'unknown segment')
    steps=(ROUND_EXPLORE_STEPS if explore else ROUND_HANDOVER_STEPS)[r-1]
    # Different stage and worker seeds. The same schedule for all three arms within a replicate.
    native=job['seed']*10000+100000+80000*r+(0 if explore else 40000)
    entry=Path(job['ckpt'])
    meta=job['meta']
    journal=_next_ledger_dir(root,'train')
    vec=DisjointPortLedgerEnv(8,journal,native,port_slot_offset=port)
    try:
        vec.parents=[CommonStart(c,native+20000+i) for i,c in enumerate(vec.parents)]
        rec=train_multi_skill_ppo_v9(vec,entry,job['program'],job['slots'],
            [sid] if explore else list(job['slots']),{k:m['archetype'] for k,m in meta.items()},
            root,job['tag'],freeze_shared=explore,
            warm_copy_from=(meta[sid]['task']['parent_skill_id'],sid) if explore else None,
            weights_by_skill={k:m['task']['reward_weights'] for k,m in meta.items() if 'task' in m},
            target_cells=meta[sid]['task']['target_cells'],focused_frac=.625 if explore else .25,
            total_env_steps=steps,rollout_len=128,chunk_len=16,ppo_epochs=5,num_mini_batch=2,
            warmup_critic_updates=2 if explore else 1,
            actor_lr=2.5e-4 if explore else 1.1e-4,actor_lr_end=5e-5 if explore else 2.5e-5,
            critic_lr=5e-4 if explore else 3.5e-4,critic_lr_end=1.2e-4 if explore else 8e-5,
            entropy_coef_start=.004 if explore else .002,entropy_coef_end=.001 if explore else .0005,
            shaping_scale=.15 if explore else .05,seed=native+31,device=device)
        rec.update(ledger=vec.counts(),journal=str(journal),native_seed=native,learner_seed=native+31,
                   initial_state_hashes=[c.first_state for c in vec.parents],
                   reset_config_digests=[c.identities for c in vec.parents],job_sha=digest(job))
        require(rec['ledger']['skill_train']==sum(rec['ledger'].values())==steps==rec['total_native_steps'],'train ledger')
        require(rec['skill_steps_total'].get(sid,0)>0 and rec['init_sha']==job['ckpt_sha'],'training did not execute')
    finally:
        vec.close()
    save_json(root/'result.json',rec)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('port',type=int)
    p.add_argument('gpu',type=int)
    args=p.parse_args()
    torch.set_num_threads(1)
    if args.gpu>=0:
        torch.cuda.set_device(args.gpu)
    device=torch.device(f'cuda:{args.gpu}' if args.gpu>=0 else 'cpu')
    root=args.root
    job=read(root/'input.json')
    ckpt=Path(job['ckpt'])
    require(sha(ckpt)==job['ckpt_sha'],'model drift')
    require(not (root/'result.json').exists(),'receipt exists')
    if job['kind']=='train':
        train(root,job,args.port,device)
    else:
        test=job['kind']=='test'
        if test:
            lock=read(DIR/'test_lock.json')
            require(job['panel'] in (*TEST,PRETEST) and job in lock['jobs'],'undeclared test')
        else:
            require(job['kind']=='dev' and job['panel'] in DEV,'undeclared eval')
        run_eval(root,'result',job['panel'],job['program'],job['slots'],ckpt,device,16,args.port,
                 evaluation=test,runner_cls=DiagnosticRunner,runner_kwargs=job['kwargs'])

if __name__=='__main__':
    main()
