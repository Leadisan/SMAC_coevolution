"""Synthetic CPU checks for routing, aligned traces and masked PPO. No native simulator."""
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import arena, train, jobs
from .archive import read_episode, validate_archive
from .contracts import CREDIT, credit, features, Route
from .policy import Option, prior, DIM


def state():
    # Public five-unit layout. One visible, jointly reachable target.
    obs = np.zeros((5, 92), np.float32)
    avail = np.zeros((5, 11), np.float32)
    avail[:, 1:7] = 1
    obs[:, :4] = 1
    obs[:, 4:13] = [1, .18, .18, 0, 1, 1, 1, 0, 0]
    obs[:, -7:-5] = 1
    obs[:, -5:-3] = np.array([[2,8], [4,6], [3,3], [2,4], [12,7]]) / 32.
    obs[np.arange(5), np.array([0,0,1,1,2])-3] = 1
    return obs, avail


def rule(k, typ):
    return dict(skill=k, when=[dict(x='type',op='=',v=typ)], until=[],
                latch=False, once=True, limit=5, duration=1, anchor='rear',
                target='shared', rank='hp', high=False)


def base_logits(model, obs, la, zi, ri, goals, hidden):
    z = torch.zeros((len(obs), 11))
    z[:, 1] = 1.
    return z, hidden


class RoleTests(unittest.TestCase):
    def test_history_and_handoffs(self):
        """Three roles, partial shared shots, intervening movement and loss of vision."""
        o, av = state()
        def frame(t):
            return arena.augment(arena.extract_live_team_state_v9(
                o,av,step_idx=t,first_contact_step=0,opening_cell=''), av)
        criteria = dict(since1=1,since2=1,peers1=2,peers2=1,shared_peers=2,peer_loss=.375)
        demand = dict(rule('3',0), when=[dict(x=x,op='=',v=v) for x,v in criteria.items()])
        rules = [rule('1',1), rule('2',0), rule('3',2), demand,
                 dict(rule('2',0), when=[dict(x='since1',op='>=',v=2),
                                        dict(x='since1',op='<',v=999)],duration=5)]
        route = Route(rules, {k:dict(task={}) for k in '123'}, frame(0))
        start = frame(0)
        first = route.assign(start)
        self.assertEqual(route.since,{1:999,2:999})
        self.assertEqual(np.flatnonzero(first['1']).tolist(),[2,3])
        self.assertEqual(np.flatnonzero(first['2']).tolist(),[0,1])
        self.assertEqual(np.flatnonzero(first['3']).tolist(),[4])
        initial = features(start, first, route.tasks)
        self.assertEqual(initial.shape,(5,11,64))
        self.assertFalse(initial[:,:,40:50].any())
        route.last = np.array([6,6,1,6,1])
        o[:,-7:-5] = np.array([.875,.75,.625,1.,.5])[:,None]
        av[3:,6] = 0.
        s = frame(1)
        groups = route.assign(s)
        self.assertEqual(list(groups),['3'])
        self.assertEqual(np.flatnonzero(groups['3']).tolist(),[0,1])
        x = features(s,groups,route.tasks)
        np.testing.assert_allclose(x[0,6,40:52],[1,.125,0,1,0,0,1,0,1,.25,.5,.375])
        np.testing.assert_allclose(x[0,6,56:],[1,1,.5,.625,.375,.25,.25,.25])
        self.assertFalse(x[0,7:,56:].any())
        self.assertTrue(x[0,2:6,52:56].any())
        route.last = np.full(5,2)
        s = frame(2)
        g = route.assign(s)
        self.assertEqual(route.since,{1:2,2:2})
        self.assertEqual(list(g),['2'])
        x = features(s,g,route.tasks)
        self.assertEqual((x[0,6,40],x[0,6,56],x[0,6,57]),(.5,1,.5))
        self.assertEqual(x[0,6,58],0.)
        # Removing enemy visibility also removes any target and movement
        # channels referring to that enemy, even with a retained attack history.
        o[:,4:13], av[:,6:] = 0.,0.
        s = frame(3)
        g = route.assign(s)
        self.assertEqual(route.since,{1:3,2:1})
        x = features(s,g,route.tasks)
        self.assertTrue(np.isfinite(x).all())
        self.assertFalse(x[:,:,50:].any())

    def test_prior_role_learning_signal(self):
        # Only the shared-target role-history channel differs across these
        # synthetic terminal transitions. All commands remain masked by legality.
        actor, _ = train.initialize(157001,'cpu')
        value = torch.nn.Linear(4,1)
        opts = [torch.optim.Adam(m.parameters()) for m in (actor,value)]
        x = torch.zeros(2,5,11,DIM)
        x[0,:,6,62] = 1.
        p = torch.full((2,5,11), -1e9)
        p[:,:,[1,6]] = 0.
        a = torch.full((2,5),6,dtype=torch.long)
        with torch.no_grad():
            self.assertTrue(torch.equal(actor(x,p),p))
            old = torch.distributions.Categorical(logits=actor(x,p)).log_prob(a)
        result = train.update(actor,value,opts,[(x,p,torch.ones_like(a,dtype=torch.bool),a,old)],
            np.zeros((2,2,4),np.float32),np.array([[1.,-1.]],np.float32),np.ones((1,2),np.float32),
            np.zeros((1,2,5),np.float32),.5,'cpu',shaping=np.zeros((1,2),np.float32))
        self.assertGreater(result['updates'],0)
        logits = actor(x,p).detach()
        relative = logits[:,:,6]-logits[:,:,1]
        self.assertTrue((relative[0]>relative[1]).all())
        self.assertTrue((logits[p<0] < -1e8).all())

    def test_phase_budgets_and_pairing(self):
        streams = set()
        for seed in range(7100,7900,100):
            budget = 450000 + train.STEPS[0]
            for rid in (2,3):
                n = train.phase_steps(rid, 'pilot')
                m = train.phase_steps(rid, 'finish')
                self.assertEqual((n, m), (32768,117800 if rid==2 else 117792))
                self.assertEqual((n%8,m%8),(0,0))
                budget += 2*n+m
                for phase in ('pilot', 'finish'):
                    base = train.native_seed(seed,rid,phase)
                    for lane in range(8):
                        for ticket in (base+lane,base+31+1307*(lane+1),base+20000+lane):
                            self.assertNotIn(ticket, streams)
                            streams.add(ticket)
            self.assertEqual(budget,1000000)
        self.assertEqual((min(streams),max(streams)),(150160000,157300007))
        for args in ((1,'pilot'),(2,'late'),(3,None)):
            with self.assertRaises(ValueError):
                train.phase_steps(*args)

    def test_job_lineage(self):
        base = {'ckpt':'frozen','sha':'0'}
        shared = {'1':dict(base,legacy=True,task={})}
        roles = [rule('2',0)]
        def make(phase,source):
            return jobs.job_for(7100,base,{**shared,'2':source},roles,'train',2,phase=phase)
        a = make('pilot',dict(task='A'))
        b = make('pilot',dict(task='B'))
        self.assertIn('1',a['lib'])
        self.assertNotEqual(a['tag'], b['tag'])
        self.assertEqual(a['steps'],train.PILOT)
        snap = dict(ckpt='pilot',sha='1',steps=train.PILOT)
        finish = make('finish',dict(task='A',**snap))
        self.assertEqual(jobs.pilot_for(finish),a)
        self.assertEqual(finish['steps'],117800)
        with patch.object(jobs,'audit',return_value={'snapshots':{'late':snap}}) as audit:
            jobs.parent_receipt(finish)
            audit.assert_called_once_with(a)
            with self.assertRaises(ValueError):
                jobs.parent_receipt(make('finish',dict(snap,task='A',sha='2')))
        with self.assertRaises(ValueError):
            make('pilot',dict(task='A',**snap))
        with self.assertRaises(ValueError):
            make('finish',dict(task='A'))

    def test_neutral_and_legality(self):
        actor = Option()
        x = torch.zeros(2, 5, 11, DIM)
        raw = torch.randn(2, 5, 11)
        legal = torch.ones_like(raw)
        legal[..., 0] = 0
        raw[..., 0] = 1e6
        p = prior(raw, legal)
        self.assertTrue(torch.equal(actor(x,p).argmax(-1), raw.masked_fill(legal < .5,-1e9).argmax(-1)))
        with torch.no_grad():
            actor.skip.weight.fill_(1e5)
        x[..., 0, :] = 9999.
        self.assertFalse((actor(x,p).argmax(-1) == 0).any())

    def test_fallback(self):
        stream = SimpleNamespace(next_spec=iter(range(80)).__next__)
        with patch.object(train, 'matches', return_value=False):
            self.assertEqual(train.sample_spec(stream, {}, 0), (64, True))
        with patch.object(train, 'matches', return_value=True):
            self.assertEqual(train.sample_spec(stream, {}, 0), (65, False))

    def test_alignment_and_parallel(self):
        o, av = state()
        rules = [rule('3',0), rule('1',1)]
        lib = {k:dict(task={}) for k in ('1','3')}
        actors = {k:Option() for k in lib}
        with torch.no_grad():
            # Perturb precisely one option. Frozen background calls STOP.
            actors['3'].skip.weight[0,2] = 3.
        w = arena.Engine(rules, lib, SimpleNamespace(hidden_dim=2), actors, 2, 'cpu')
        with patch.object(arena, 'frozen_logits', base_logits):
            w.reset_envs([1,0], np.stack((o,o)), np.stack((av,av)))
            a = w.act(np.stack((o,o)), np.stack((av,av)), [1,0])
            self.assertEqual(a[0].tolist(), [6,6,1,1,1])
            b = w.act(o[None], av[None], [1])
            self.assertEqual(b[0].tolist(), [1]*5)
            w.on_terminal(1,o,av)
            w.on_terminal(0,o,av)
        t = w.get_env_telemetry(1)
        json.dumps(t, allow_nan=False)
        start, nxt, final = t['trace']
        self.assertEqual(start['prefix'],sha256(b'').hexdigest()[:16])
        self.assertEqual(nxt['prefix'],sha256(np.asarray(a[0],dtype='<i8').tobytes()).hexdigest()[:16])
        self.assertEqual(start['obs'],arena.fingerprint(o,av))
        self.assertNotEqual(start['obs'],arena.fingerprint(o,np.zeros_like(av)))
        self.assertEqual(start['meta']['opportunities'],['3','1'])
        self.assertEqual(start['meta']['targets'],[0,0,0,0,-1])
        self.assertEqual(start['roles'],['3','3','1','1','base'])
        self.assertEqual(start['joint'],5)
        self.assertEqual(start['legal'],[1]*5)
        self.assertEqual(start['enemy'],[1.,-1.,-1.,-1.,-1.])
        self.assertEqual(t['entries'],{'3':0,'1':0})
        self.assertEqual(nxt['roles'],['base']*5)
        self.assertEqual(t['parallel_steps'],1)
        self.assertEqual(t['total_alive_agent_steps'],10)
        self.assertEqual(final['prefix'],t['actions_sha256'][:16])
        self.assertEqual(final['roles'],[])
        self.assertEqual(final['commands'],[])
        self.assertEqual(w.get_env_telemetry(0)['total_episode_steps'],1)

    def test_collision(self):
        a = np.array([True,False,False,False,False])
        with self.assertRaises(ValueError):
            arena.check_groups({'1':a,'2':a},np.ones(5,bool),'12')
        with self.assertRaises(ValueError):
            arena.check_groups({'1':a},~a,'1')

    def test_actual_avail_and_damage_split(self):
        o, av = state()
        av[0, 6] = 0.
        n = train.successor(o,av)
        self.assertEqual(n['shoot'].sum(),4)
        # Two roles command one enemy. Commands alone give zero. Unobserved kills give zero.
        s = dict(n, anchor=n['xy'], nearxy=n['xy'], centroid=n['xy'].mean(0),
                 alive_count=5, friend=np.arange(5), goal=np.zeros(5,int), enemy_visible=True)
        mask = np.array([False,True,True,False,False])
        action = np.array([1,6,6,1,1])
        task = dict(reward=dict(dict.fromkeys(CREDIT,0),trade=4))
        z = credit(s,n,mask,action,'1',task)
        self.assertEqual(z.sum(),0.)
        n = dict(n,enemy_hp=np.zeros(5))
        np.testing.assert_allclose(credit(s,n,mask,action,'1',task), mask.astype(float)*.5)
        n = dict(n,visible=np.zeros(5,bool))
        self.assertEqual(credit(s,n,mask,action,'1',task).sum(),0.)

    def test_single_immediate_credit(self):
        mask = torch.tensor([[[True,False]], [[True,False]]])
        local = torch.tensor([[[1.,0.]], [[-1.,0.]]])
        term = torch.ones((2,1))
        shaping = torch.tensor([[.34],[-.34]])
        adv = train.gae(torch.zeros(3,1),shaping,term)
        self.assertTrue(torch.equal(shaping,adv))
        delta = train.actor_advantage(adv,shaping,local,mask,.4)
        self.assertGreater(float(delta[0]),0.)
        self.assertLess(float(delta[1]),0.)
        # Group bonus must not survive as a second immediate signal.
        neutral = train.actor_advantage(adv,shaping,torch.zeros_like(local),mask,.4)
        self.assertTrue(torch.equal(neutral,torch.zeros_like(neutral)))
        delayed = train.gae(torch.zeros(3,1),shaping,torch.tensor([[0.],[1.]]))
        self.assertLess(float(delayed[0]),float(adv[0]))

    def test_empty_and_nonempty_update(self):
        actor, initial = train.initialize(1234,'cpu')
        _, same = train.initialize(1234,'cpu')
        self.assertEqual(initial,same)
        value = torch.nn.Linear(4,1)
        opts = [torch.optim.Adam(m.parameters()) for m in [actor,value]]
        x = torch.randn(2,5,11,DIM)
        p = torch.zeros(2,5,11)
        a = torch.ones(2,5,dtype=torch.long)
        d = torch.distributions.Categorical(logits=p)
        obs = np.zeros((3,2,4),np.float32)
        r = np.array([[1.,0.],[0.,-1.]],np.float32)
        mask = torch.zeros_like(a,dtype=torch.bool)
        frames = [(x,p,mask,a,d.log_prob(a))]*2
        def update():
            return train.update(actor,value,opts,frames,obs,r,np.ones_like(r),
                np.zeros((2,2,5),np.float32),.5,'cpu',shaping=np.zeros_like(r))
        self.assertEqual(update(),dict(active=0,updates=0))
        self.assertEqual(float(actor.skip.weight.detach().norm()),0.)
        mask[:,1:3] = True
        x[1, :, 1, 0] += 3.
        outcome = update()
        self.assertEqual(outcome['active'],8)
        self.assertGreater(outcome['updates'],0)
        self.assertGreater(float(actor.skip.weight.detach().norm()),0.)

    def test_full_training_archive(self):
        """Exercise the rollout loop including auto-resets, wins, losses and budget cuts."""
        class Channel:
            first_state = 'mock'

            def __init__(self, w):
                self.w = w
                self.identities = []
                self.t = 0

            def send(self, message):
                if message[0] == 'reset':
                    self.identities.append('mock')
                    self.t = 0
                else:
                    self.t += 1

            def recv(self):
                o, a = state()
                o[:, -7] -= self.t / 32
                s = np.full(4, 412345., np.float32)  # privileged critic input
                if self.t == 0:
                    return o, s, a, {}
                return o, s, a, .5, self.t == 2+self.w//4, dict(battle_won=(self.w%2 == 0))

        def env(n, journal, seed, port_slot_offset):
            journal.mkdir(parents=True)
            return SimpleNamespace(parents=[Channel(i) for i in range(n)],
                                   obs_shape=92, state_shape=4, close=lambda:None,
                                   column=nullcontext,
                                   counts=lambda:dict(skill_train=32))

        task = dict(reward=dict.fromkeys(CREDIT,1))
        job = dict(round=1, learner='1', seed=7100, plan=[rule('1',0)], base={},
                   lib={'1':dict(task=task)}, tag='synthetic')
        base = torch.nn.Linear(1,1).requires_grad_(False)
        base.hidden_dim = 2
        with TemporaryDirectory() as tmp, \
                patch.object(train, 'DisjointPortLedgerEnv', env), \
                patch.object(train, 'CommonStart', lambda p,_:p), \
                patch.object(train, 'SMACv2EpisodeFactory', return_value=None), \
                patch.object(train, 'sample_spec', return_value=({},False)), \
                patch.object(train, 'load_actors', return_value=(base,{})), \
                patch.object(arena, 'frozen_logits', base_logits):
            receipt = json.loads(json.dumps(train.train(Path(tmp),job,0,'cpu',32),allow_nan=False))
            self.assertTrue(validate_archive(receipt,deep=True))
            self.assertFalse(receipt['inactive'])
            self.assertIsNone(receipt['warm_sha'])
            self.assertNotEqual(receipt['initial_net'],receipt['final_net'])
            source = dict(task=task,**receipt['snapshots']['late'])
            second = dict(job,phase='finish',lib={'1':source})
            finish = train.train(Path(tmp)/'finish',second,0,'cpu',32)
            self.assertTrue(validate_archive(finish,deep=True))
            self.assertEqual(finish['initial_net'],receipt['final_net'])
            self.assertEqual(finish['warm_sha'],source['sha'])
            self.assertEqual(finish['prior_steps'],32)
            self.assertNotEqual(finish['native_seed'],receipt['native_seed'])
            self.assertNotEqual(finish['final_net'],finish['initial_net'])
            self.assertNotEqual(receipt['snapshots']['late']['ckpt'],finish['snapshots']['late']['ckpt'])
            with self.assertRaisesRegex(ValueError,'checkpoint drift'):
                train.initialize(1,'cpu',dict(source,sha='forged'))
            # Never-used actor, including a nonzero warm start, gets no updates.
            for spec in (job,second):
                silent = dict(spec,plan=[rule('1',8)])
                out = train.train(Path(tmp)/('empty_'+spec.get('phase','pilot')),silent,0,'cpu',32)
                self.assertTrue(out['inactive'])
                self.assertEqual(out['stats']['active'],0)
                self.assertEqual(out['stats']['updates'],0)
                self.assertEqual(out['initial_net'],out['final_net'])
            idx = receipt['archive']
            episodes = idx['episodes']
            self.assertEqual(receipt['stats']['archived_steps'],32)
            self.assertEqual([sum(e['win'] is w for e in episodes) for w in (True,False,None)],[6,6,4])
            steps = []
            for i,e in enumerate(episodes):
                frames = read_episode(receipt,i,include_obs=True)
                self.assertEqual(len(frames),e['steps']+1)
                self.assertEqual(frames[-1]['term'],e['win'] is not None)
                self.assertNotIn('412345.',json.dumps(frames))
                self.assertNotIn('public_obs',read_episode(receipt,i)[0])
                for t,f in enumerate(frames):
                    av = (np.asarray(f['avail'])[:,None] >> np.arange(11)) & 1
                    self.assertEqual(f['obs'],arena.fingerprint(f['public_obs'],av))
                    self.assertEqual(f['step'],t)
                    self.assertAlmostEqual(f['public_obs'][0][-7],1-t/32)
                    if f['commands']:
                        steps.append(e['start']+8*t)
                        self.assertTrue(av[np.arange(5),f['commands']].all())
                        self.assertEqual(f['reward'],.5)
                        self.assertFalse(f['term'])
            self.assertEqual(sorted(steps),list(range(32)))
            with self.assertRaises(ValueError):
                read_episode(receipt,-1)
            with Path(idx['path']).open('r+b') as stream:
                stream.write(b'bad')
            with self.assertRaises(ValueError):
                read_episode(receipt,0)
            with self.assertRaises(ValueError):
                validate_archive(receipt,deep=True)


if __name__ == '__main__':
    unittest.main()
