"""Development and synthetic checks. Never open test outcomes."""
import itertools
import json
import unittest
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch
import torch
import numpy as np
from .common import DIR,read,require
from .contracts import events,transition,Route,parents,overlay,EMPTY,CELLS
from .policy import prior,Option
from .evidence import windows,admit,pairs,summary,alternatives
from .panels import MAIN,EXP,panel,identities,SPLITS
from .jobs import job_for
from .study import training_job
from .preflight import TASK,MODEL
from .report import seed_p
from .train import gae,initialize
from .seal import call_keys
from . import upper
from paper_coev.coev_v5.llm_driver import EventAudit,parse_json
from jsonschema import Draft202012Validator

def state():
    return dict(utypes=np.array([0,1,2]),vit=np.array([.6,1.,1.]),nearest_en_dist=np.array([.7,.2,.8]),
        can_attack=np.array([False,True,False]),shoot=np.array([[0,0,0],[1,0,0],[0,0,0]],bool),
        edge=np.array([True,False,True]),visible=np.array([True,False,False]),enemy_hp=np.array([.4,0,0]),
        alive=np.ones(3,bool),phase='first_contact',step_idx=0,opening_cell=CELLS[0],wide=True,live_spread=4.,
        enemy_visible=True,min_ally_spacing=1.,isolated_ally_id=0,xy=np.array([[1.,2.],[5.,2.],[7.,2.]]))
class ContractTests(unittest.TestCase):
    def test_seed_after_load(self):
        a,sha=initialize(101,'cpu')
        Option()
        Option()
        b,other=initialize(101,'cpu')
        self.assertEqual(sha,other)
        self.assertTrue(all(torch.equal(i,j) for i,j in zip(a.parameters(),b.parameters())))
        self.assertNotEqual(sha,initialize(102,'cpu')[1])
    def test_native_second_round(self):
        a,b=[read(DIR/f'preflight/rehearse_{i}/trained.json') for i in (0,1)]
        self.assertEqual(a['first'],b['first'])
        self.assertEqual(a['initial_net'],b['initial_net'])
        self.assertNotEqual(a['snapshots']['late']['sha'],b['snapshots']['late']['sha'])
        self.assertNotIn('retained_r1',a['stats'])
        self.assertGreater(b['stats']['retained_r1'],0)
        for v in (a,b):
            self.assertTrue(v['old_unchanged'])
            self.assertGreater(v['stats']['support'],0)
            self.assertEqual(v['steps']['skill_train'],3072)
    def test_abi(self):
        d=DIR/'preflight/abi1'
        a,b=[read(d/(p+'.json')) for p in ('zero','parent')]
        self.assertEqual(windows(a,b,'r1')['changed'],0)
        self.assertFalse(admit(windows(a,b,'r1')))
        self.assertEqual(read(d/'passed.json')['six'],8)
        self.assertEqual(pairs(a,b)['actions_changed'],0)
    def test_commands(self):
        logits=torch.randn(3,5,11)
        av=torch.ones_like(logits)
        av[:,:,0]=0
        av[:,:,9:]=0
        p=prior(logits,av,torch.ones(3,5,dtype=torch.bool))
        out=Option()(torch.rand(3,5,41),torch.rand(3,5,5,14),p)
        self.assertTrue(torch.equal(out,p))
        self.assertTrue(torch.equal(out.argmax(-1),logits.masked_fill(av<.5,-1e9).argmax(-1)))
    def test_legal_events(self):
        st=state()
        e=events(st)
        self.assertEqual(e['fire_edge'],0)
        self.assertEqual(e['front_guard'],1)
        self.assertEqual(e['giant_cover'],2)
        self.assertEqual(e['march_fire'],1)
        self.assertNotIn('shared_target',e)
    def test_death_no_geometry_bonus(self):
        a=state()
        b=deepcopy(a)
        b['alive'][2]=False
        b['xy'][2]=b['xy'][0]
        _,v=transition(a,b,dict(lead=0,helpers=[1,2],target=0,second=False),[1,6,1],TASK)
        self.assertLess(v[0],0.)
        self.assertEqual(v[2],0.)
    def test_disappear(self):
        a=state()
        b=deepcopy(a)
        b['visible'][0]=False
        b['enemy_hp'][0]=0.
        _,v=transition(a,b,dict(lead=0,helpers=[1,2],target=0,second=True),[6,6,6],TASK)
        self.assertEqual(sum(v[1:]),0.)
    def test_bound_and_handover(self):
        t=dict(TASK,handover='release_helpers')
        plan=overlay(EMPTY,'r1',t)
        r=Route(plan,{'r1':dict(task=t)})
        a=state()
        c=r.resolve(a,{'contact':0})
        self.assertEqual(c['agents'],[0,1,2])
        a['step_idx']=6
        self.assertEqual(r.resolve(a,{'contact':2})['agents'],[0])
        a['step_idx']=12
        self.assertIsNone(r.resolve(a,{'contact':2}))
        a['step_idx']=16
        self.assertEqual(r.resolve(a,{'contact':2})['lead'],2)
    def test_feedback_and_replay(self):
        b=training_job(3100,MODEL,{},EMPTY,1,TASK)
        j=training_job(3100,MODEL,{},dict(layers=[],background=[dict(melee='peel')]),1,TASK)
        self.assertNotEqual(b['tag'],j['tag'])
        self.assertEqual(b['lib'],j['lib'])
        self.assertEqual(job_for(3100,MODEL,{'r1':dict(task=TASK)},EMPTY,'dev',EXP),
                         job_for(3100,MODEL,{},EMPTY,'dev',EXP))
        with self.assertRaises(ValueError):job_for(3100,MODEL,{},EMPTY,'dev',MAIN)
    def test_gate(self):
        w=dict(n=14,changed=3,saved=0,lost=0,means=dict(score=0,team_hp_delta=0))
        self.assertFalse(admit(w))
        self.assertTrue(admit(dict(w,saved=2)))
        self.assertFalse(admit(dict(w,saved=2,changed=0)))
    def test_real_training(self):
        a,b=[read(DIR/f'preflight/ppo1_{i}/trained.json') for i in (0,1)]
        self.assertEqual(a['first'],b['first'])
        self.assertNotEqual(a['snapshots']['late']['sha'],b['snapshots']['late']['sha'])
        for v in (a,b):
            self.assertTrue(v['old_unchanged'])
            self.assertGreater(v['attack_norm'],0)
            self.assertGreater(v['move_norm'],0)
            self.assertEqual(v['steps']['skill_train'],4096)
    def test_gae_handover(self):
        rew=torch.tensor([[0.],[1.],[.8],[4.]])
        stopped=torch.tensor([[0.],[0.],[1.],[1.]])
        x=gae(torch.zeros(5,1),rew,stopped)
        self.assertAlmostEqual(x[2].item(),.8,5)
        self.assertGreater(x[0].item(),1.)
    def test_order(self):
        self.assertEqual(seed_p([1]*8),2/256)
        self.assertEqual(seed_p([0]*8),1.)
        self.assertEqual(len(set(call_keys(3100,'full')+call_keys(3100,'precommit'))),11)
    def test_disjoint(self):
        self.assertEqual(len(identities()),sum(len(panel(k)['cases']) for k in SPLITS))
    def test_prompt(self):
        c=summary(read(DIR/'preflight/abi1/plain.json'))
        ctx=dict(diagnosis=c,tasks={})
        task=dict(TASK,gap='a specific gap',feedback_used='forecast only',expected_role_change='fewer helpers',falsifier='losing games')
        def mock(label,prompt,schema,verify,**kwargs):
            self.assertIn('k_kiteafter',prompt)
            Draft202012Validator(schema).validate(task)
            verify(task)
            return task
        with patch.object(upper,'query',mock):
            self.assertEqual(upper.demand('fixture',ctx),task)
        ctx.update(cards={'r1':{'admitted':False}},tasks={'r1':task})
        def mockplan(label,prompt,schema,verify,**kwargs):
            sample=dict(evidence='current weak',opportunity_cost='costly',next_gap='retreat',
                    candidates=[dict(reason='test one',**x) for x in [EMPTY,parents(overlay(EMPTY,'r1',task)),overlay(EMPTY,'r1',task)]])
            Draft202012Validator(schema).validate(sample)
            with self.assertRaises(ValueError):verify(sample)
        with patch.object(upper,'query',mockplan):
            upper.replan('fixture',ctx)
    def test_event_stream(self):
        p=DIR/'preflight/model'
        a=read(p/'accepted.json')
        f=p/a['attempt']
        r=read(f/'result.json')
        st=EventAudit('codex','gpt-6.3-astra',Path(r['cwd']),read(f/'schema.json'))
        for line in (f/'events.jsonl').read_text().splitlines():st.feed(parse_json(line))
        self.assertEqual(st.result(),a['answer'])
        self.assertEqual(st.session,r['conversation_id'])
        self.assertEqual(a['effort'],'high')
if __name__=='__main__':unittest.main()
