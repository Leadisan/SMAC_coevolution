"""Synthetic orchestration checks, isolated from study directories and all native actions."""
import tempfile
from copy import deepcopy
from concurrent.futures import Future
from contextlib import ExitStack
from pathlib import Path
import unittest
from unittest.mock import patch
from . import study,jobs,seal,upper
from .common import digest,DIR,exact,read
from .contracts import EMPTY,overlay,parents
from .preflight import TASK,MODEL
from .panels import EXP,panel
from .train import STEPS

class ControllerTest(unittest.TestCase):
    def test_controller_and_receipts(self):
        with tempfile.TemporaryDirectory(dir=DIR/'preflight') as tmp,ExitStack() as stack:
            root=Path(tmp)
            seed=3100
            def run_dir(s):return root/f's{s}'
            f=run_dir(seed)/'stage1.exit'
            f.parent.mkdir(parents=True)
            f.write_text('0')
            answers={}
            checks={}
            def call(label,ctx):
                k='demand_'+label
                task=dict(TASK,name=label,event='contact' if label.endswith('r1') else 'midfight')
                answers[k]=task
                p=root/'calls'/k
                exact(p/'accepted.json',dict(attempt='fake',answer=task))
                (p/'fake').mkdir()
                import json
                (p/'fake/prompt.txt').write_text(json.dumps(ctx,sort_keys=True))
                return task
            def plan(label,ctx):
                first=overlay(EMPTY,'r1',TASK)
                candidates=[first,parents(first),EMPTY]
                ans=dict(candidates=[dict(q,reason='fixture') for q in candidates],next_gap='test')
                answers['replan_'+label]=ans
                return ans
            def submit(j):
                with jobs.LOCK: return execute(j)
            def execute(j):
                tag=j['tag']
                d=root/'mock'/tag
                exact(d/'job.json',j)
                if j['kind']=='train':
                    r=dict(stats=dict(active=10,support=5),snapshots={k:dict(ckpt=k,sha=tag,steps=1) for k in ['early','late']})
                    checks[tag]=dict(job=digest(j),steps=STEPS[j['round']-1],n=0)
                else:
                    p=panel(j['panel'])
                    checks[tag]=dict(job=digest(j),steps=100,n=p['n_episodes'])
                    chosen=[a['skill'] for a in j['plan']['layers'] if a['use']=='learned']
                    score=8+len(chosen)
                    ep=[]
                    for i in range(16):
                        w={l['skill']:dict(entry='fixed',actions='trial' if l['skill'] in chosen else 'parent',
                            score=.1 if l['skill'] in chosen else .01,lead_alive=1,partner_deaths=0,group_loss=0,
                            team_hp_delta=0,attack_commands=3,stop_commands=0,frames=12,raw={}) for l in j['plan']['layers']}
                        t=dict(opening_cell='compact_melee',wide=False,giant=False,executed_commands={},windows=w,
                          skill_step_counts={l:10 for l in chosen},guide_counts={},first_loss=None,trace=[],
                          actions_sha256=str(chosen),opportunities={'contact':0})
                        ep.append(dict(case_id=str(i+1),seed=i,initial_state_hash='a'*64,strict_restart=True,won=int(i<score),planner_telemetry=t))
                    r=dict(wins=score,n=16,episodes=ep)
                exact(d/'result.json',dict(r,job_sha=digest(j)))
                fut=Future()
                fut.set_result(d/'result.json')
                return fut
            for module in (seal,study):
                stack.enter_context(patch.object(module,'run_dir',run_dir))
                stack.enter_context(patch.object(module,'base_model',lambda _:MODEL))
                stack.enter_context(patch.object(module,'DIR',root))
            stack.enter_context(patch.object(study,'log',lambda *a,**k:None))
            stack.enter_context(patch.object(study,'submit',submit))
            stack.enter_context(patch.object(jobs,'submit',submit))
            stack.enter_context(patch.object(upper,'demand',call))
            stack.enter_context(patch.object(upper,'replan',plan))
            stack.enter_context(patch.object(seal,'JOBS',root/'mock'))
            stack.enter_context(patch.object(seal,'budget',lambda d,n:dict(d)))
            stack.enter_context(patch.object(seal,'answer',lambda k:answers[k]))
            for k,n,x in [('bc_init',20000,'demo'),('s1a_atomic',180000,'skill_train'),('s1b_coop',250000,'skill_train')]:
                exact(run_dir(seed)/'stage1_kbase'/k/('bc_receipt.json' if x=='demo' else 'receipt.json'),
                    dict(resets=[],journal={x:n}))
            plans=study.seed_run(seed)
            self.assertEqual(len(plans),11)
            calls={k:dict(attempts=1,usage=dict(input_tokens=1,output_tokens=1)) for k in answers}
            budgets=seal.audit_seed(seed,checks,calls,set())
            self.assertEqual(budgets['full']['games'],7104)
            self.assertEqual(budgets['precommit']['train'],1000000)
