"""An isolated, finite-horizon skill task; native battle reward is never optimized.

Historical rule trajectories inform the task, not student actions. The student is
a fresh goal-conditioned recurrent CTDE PPO policy using the existing learner.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np
import torch

from paper_coev.config import ROOT, configure_runtime
configure_runtime()
from paper_coev.networks import RecurrentCTDEActorCritic, SinglePolicyRunner, make_model
from paper_coev.ppo_trainer import train_mappo_skill
from paper_coev.protocol import save_json, digest, case_to_spec, assert_paired
from paper_coev.vec_env import SubprocSMACVecEnv, SMACv2EpisodeFactory, generate_frozen_panel, exact_mcnemar, wilson_ci

OUT = ROOT / 'paper_coev/runs/llm_goal_regroup_20261210'
DEVICE = torch.device('cpu')
HORIZON, RADIUS, MIN_HEALTH = 24, 3.5, .85
SEED, N_ENVS, BUDGET = 6_102_101, 8, 32768


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def goal_from_xy(xy):
    # An upper-layer goal parameter, fixed for one invocation; not an action rule.
    return np.clip(np.mean(xy, axis=0), [3., 4.], [8., 28.])


def own(obs):
    assert obs.shape == (5, 92)
    return obs[:, 87:89].astype(np.float64) * 32., obs[:, 85:87].astype(np.float64)


class Task:
    def __init__(self, obs):
        xy, hp = own(obs)
        self.goal = goal_from_xy(xy)
        self.t = 0
        self.streak = 0
        self.previous = self.measure(obs)
        self.initial = dict(self.previous)
        assert self.initial['alive'] == 5

    def measure(self, obs):
        xy, hp = own(obs)
        alive = hp[:, 0] > 0
        dist = np.linalg.norm(xy - self.goal, axis=1)
        # Dead slots cannot disappear from the geometric or vitality denominator.
        dist = np.where(alive, dist, 32.)
        return dict(alive=int(alive.sum()), health=float(hp.mean()),
                    mean_distance=float(dist.mean()), max_distance=float(dist.max()),
                    deficit=float(np.maximum(dist - RADIUS, 0).mean() / 16.))

    def observe(self, obs):
        xy, _ = own(obs)
        extra = np.column_stack([(self.goal[0]-xy[:, 0])/16.,
                                 (self.goal[1]-xy[:, 1])/16.,
                                 np.full(5, self.goal[0]/32.),
                                 np.full(5, self.goal[1]/32.),
                                 np.full(5, (HORIZON-self.t)/HORIZON)])
        return np.concatenate([obs, extra.astype(np.float32)], axis=-1)

    def state(self, state):
        return np.concatenate([state, np.array([*self.goal/32., (HORIZON-self.t)/HORIZON], np.float32)])

    def advance(self, obs, native_done=False, dense=True):
        self.t += 1
        m = self.measure(obs)
        eligible = m['alive'] == 5 and m['health'] >= MIN_HEALTH
        self.streak = self.streak + 1 if eligible and m['max_distance'] <= RADIUS else 0
        success = self.streak >= 2
        failed = not success and (not eligible or native_done or self.t >= HORIZON)
        done = success or failed
        progress = 4. * (self.previous['deficit'] - m['deficit']) if dense else 0.
        health_cost = 4. * max(0., self.previous['health'] - m['health'])
        reward = progress - health_cost - .01 + 2.*success - 1.*failed
        reason = ('success' if success else 'casualty' if m['alive'] < 5 else
                  'health_limit' if m['health'] < MIN_HEALTH else
                  'native_terminal' if native_done else 'timeout' if failed else 'active')
        self.previous = m
        return float(reward), bool(done), dict(**m, skill_success=bool(success),
            skill_steps=self.t, reason=reason, progress_reward=progress, health_cost=health_cost,
            goal=self.goal.tolist(), initial=self.initial)


class SkillVec:
    def __init__(self, vec, dense):
        self.vec, self.dense = vec, dense
        self.obs_shape = vec.obs_shape + 5
        self.state_shape = vec.state_shape + 3
        self.episode_limit = HORIZON
        self.tasks = [None] * vec.n_envs
        self.records = []
        self.native_reward_ignored = 0.
        self.illegal_actions = 0
        self.steps = 0

    def __getattr__(self, key):
        return getattr(self.vec, key)

    def set_regime(self, regime, seed):
        assert regime == 'pure_reflect'
        self.vec.set_regime(regime, seed)
        self.factories = [SMACv2EpisodeFactory(regime=regime, seed=seed+10007*(i+1)) for i in range(self.n_envs)]

    def spec(self, i):
        while True:
            s = self.factories[i].next_spec()
            xy = np.asarray(s['ally_start_positions'])
            if np.linalg.norm(xy-goal_from_xy(xy), axis=1).max() >= 7.:
                return s

    def reset_all(self):
        o, s, a, m = self.vec.reset_all([self.spec(i) for i in range(self.n_envs)])
        self.tasks = [Task(x) for x in o]
        self.avail = a.copy()
        return (np.stack([t.observe(x) for t,x in zip(self.tasks,o)]),
                np.stack([t.state(x) for t,x in zip(self.tasks,s)]), a, m)

    def step_auto(self, actions):
        self.illegal_actions += int(sum(self.avail[i,j,int(actions[i,j])] < .5
            for i in range(self.n_envs) for j in range(5)))
        assert self.illegal_actions == 0
        for c,a in zip(self.parents,actions):
            c.send(('step', [int(x) for x in a]))
        results = [c.recv() for c in self.parents]
        out, reset = [], []
        for i,(o,s,a,native_r,native_done,_) in enumerate(results):
            self.steps += 1
            self.native_reward_ignored += float(native_r)
            task = self.tasks[i]
            r,d,rec = task.advance(o, native_done, self.dense)
            info = {}
            if d:
                self.records.append(dict(rec, at_env_step=self.steps, worker=i))
                # Compatibility only. Production learner's `win_rate` means skill success here.
                info = dict(battle_won=rec['skill_success'], skill_success=rec['skill_success'],
                            obs_term=task.observe(o), avail_term=a, native_terminal=bool(native_done))
                self.parents[i].send(('reset', self.spec(i)))
                reset.append(i)
            out.append([o,s,a,r,d,info])
        for i in reset:
            o,s,a,meta = self.parents[i].recv()
            out[i][:3] = [o,s,a]
            out[i][5]['next_meta'] = meta
            self.tasks[i] = Task(o)
        self.avail = np.stack([x[2] for x in out])
        return (np.stack([t.observe(x[0]) for t,x in zip(self.tasks,out)]),
                np.stack([t.state(x[1]) for t,x in zip(self.tasks,out)]), self.avail.copy(),
                np.asarray([x[3] for x in out],np.float32), np.asarray([x[4] for x in out],bool),
                [x[5] for x in out])


def reference():
    records, files = [], {}
    base = ROOT/'artifacts/protoss95_glm_20261125/data_g_demo'
    for group in ('nat', 'hard'):
        for p in sorted((base/group).glob('part_00_00[0-3].npz')):
            files[str(p.relative_to(ROOT))] = sha(p)
            with np.load(p, allow_pickle=False) as z:
                # Do not access action labels, enemy state, outcome, or reward arrays.
                lengths, ally, phase, seeds = (z[k] for k in ('len','ally','phase','seed'))
                off = 0
                for i,n in enumerate(lengths):
                    a, ph = ally[off:off+n], phase[off:off+n]
                    off += int(n)
                    js = np.flatnonzero(ph==1)
                    if not len(js):
                        continue
                    j = int(js[0])
                    xy0, xy = a[0,:,1:3], a[j,:,1:3]
                    records.append(dict(group=group, seed=int(seeds[i]), combat_start_step=j,
                        initial_max_radius=float(np.linalg.norm(xy0-xy0.mean(0),axis=1).max()),
                        handover_max_radius=float(np.linalg.norm(xy-xy.mean(0),axis=1).max()),
                        handover_center=xy.mean(0).tolist(), alive=int(a[j,:,6].sum()),
                        vitality_retention=float(a[j,:,3:5].sum()/a[0,:,3:5].sum())))
    assert len(records) == 200
    summary = {}
    for group in ('nat','hard'):
        rr = [r for r in records if r['group']==group and r['combat_start_step']>0]
        summary[group] = dict(n_with_muster=len(rr), **{k:np.quantile([r[k] for r in rr],[.25,.5,.75]).tolist()
            for k in ('combat_start_step','initial_max_radius','handover_max_radius','vitality_retention')})
    save_json(OUT/'reference_evidence.json',dict(files=files, records=records, summary=summary,
        used_arrays=['len','ally','phase','seed'], forbidden_student_inputs=['base','exec','rule policy code'],
        caveat='Historical native-unit behavior informs an abstract task; it is not a matched teacher score in the official environment.'))
    return files, summary


def checks():
    obs = np.zeros((5,92),np.float32)
    obs[:,85:87] = 1
    obs[:,87:89] = np.array([[2,4],[2,28],[14,4],[14,28],[8,16]])/32.
    t = Task(obs)
    closer = obs.copy()
    xy,_ = own(obs)
    closer[:,87:89] = (xy*.75+t.goal*.25)/32.
    r,done,rec = t.advance(closer)
    assert r > 0 and not done
    sparse = Task(obs)
    rs,_,_ = sparse.advance(closer,dense=False)
    assert abs(rs+.01)<1e-9
    compact = obs.copy(); compact[:,87:89] = t.goal/32.
    _,d1,_ = t.advance(compact)
    _,d2,r2 = t.advance(compact)
    assert not d1 and d2 and r2['skill_success']
    dead = compact.copy(); dead[0] = 0
    t = Task(obs); _,d,rec = t.advance(dead)
    assert d and not rec['skill_success'] and rec['alive']==4
    t = Task(obs)
    for i in range(HORIZON):
        _,d,rec = t.advance(obs)
        assert d == (i==HORIZON-1)
    assert rec['reason']=='timeout'
    changed = obs.copy(); changed[:,:85] = 100
    assert Task(obs).initial == Task(changed).initial
    assert Task(obs).observe(obs).shape == (5,97)
    # Exercise the real wrapper's terminal/reset boundary without a simulator.
    fresh = obs.copy(); fresh[:,87] += .02
    avail = np.ones((5,11),np.float32)
    class Pipe:
        def send(self, message): self.command = message[0]
        def recv(self):
            if self.command == 'step':
                return dead.copy(),None,avail.copy(),999.,True,{}
            assert self.command == 'reset'
            return fresh.copy(),np.zeros(10,np.float32),avail.copy(),{}
    class Vec:
        n_envs=1; obs_shape=92; state_shape=10
        parents=[Pipe()]
    w=SkillVec(Vec(),True)
    w.tasks=[Task(obs)]; w.avail=avail[None]; w.spec=lambda i: None
    no,ns,na,r,d,infos=w.step_auto(np.ones((1,5),int))
    assert d.tolist()==[True] and no.shape==(1,5,97) and ns.shape==(1,13)
    assert np.array_equal(no[0,:,:92],fresh)
    assert np.array_equal(infos[0]['obs_term'][:,:92],dead)
    assert not infos[0]['battle_won'] and w.tasks[0].t==0
    assert r[0]<10 and w.native_reward_ignored==999.
    return dict(progress_positive=True,sparse_no_progress=True,two_step_handover=True,
                no_death_shortcut=True,finite_horizon_terminal=True,reward_allied_own_only=True,
                actor_obs_dim=97,native_reward_coefficient=0,terminal_reset_separation=True,
                native_reward_not_passed_to_ppo=True)


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():
        raise RuntimeError('Study already prepared; do not overwrite a frozen protocol')
    files, stats = reference()
    panel = generate_frozen_panel(OUT/'candidate_panel128.json','protoss','pure_reflect',128,9_620_100,
                                 study='skill_task',suite='goal_regroup_diagnostic')
    cases=[]
    for c in panel['cases']:
        xy=np.array(c['reset_config']['ally_start_positions']['item'])
        if np.linalg.norm(xy-goal_from_xy(xy),axis=1).max() >= 7.:
            cases.append(c)
        if len(cases)==48: break
    assert len(cases)==48
    panel.update(cases=cases,n_episodes=48,sha256=digest(cases))
    save_json(OUT/'panel48.json',panel)
    contract=dict(schema='llm-authored-skill-task-v1', skill='low_damage_regroup',
        author='Codex assistant in this user session; no separate external model request',
        origin='LLM abstraction of existing FrozenG training trajectories; historical rule origin retained',
        objective='Bring all five allies within radius 3.5 of the upper-specified rally point for two consecutive steps while retaining at least 0.85 mean normalized HP/shield.',
        scope='First task: dispersed, initially healthy Protoss 5v5 reflect openings; not a full-battle policy.',
        goal_binding='At invocation, allied position centroid clamped to x=[3,8], y=[4,28]; fixed until termination. This is an explicit upper goal, not a primitive controller.',
        initiation='Five living healthy allies; sampled initial maximum distance to goal >=7 map units.',
        success=dict(all_alive=5,max_distance=RADIUS,consecutive_steps=2,min_mean_hp_shield=MIN_HEALTH),
        failure=['any ally dead','mean normalized HP/shield below 0.85','native battle ends before task success','24-step deadline'],
        horizon=HORIZON, timeout_semantics='Contractual finite-horizon failure; done=1, bootstrap=0; recurrent memory cleared before next task.',
        actor='Local obs92 plus goal-relative dx,dy/16, goal absolute x,y/32 and remaining fraction (97); previous action and agent ID in existing flat recurrent actor.',
        critic='Global state plus goal x,y/32 and remaining fraction; no global state used in actor, reward or target binding.',
        reward=dict(dense='4*(D_prev-D_next)-4*max(0,H_prev-H_next)-0.01+2*success-1*failure',
            sparse_control='-4*max(0,H_prev-H_next)-0.01+2*success-1*failure',
            D='mean(max(distance_to_goal-3.5,0))/16 over all five fixed slots; dead distance=32',
            H='mean of normalized HP and shield over all five fixed slots',native_battle_reward_coefficient=0,
            note='Designed task objective, not policy-invariant shaping of native battle reward.'),
        deployment='Learned checkpoint chooses every primitive action; terminate and hand state/control back to upper at success/failure. Training resets then begin an independent new task.',
        excluded=['BC labels','teacher actions at runtime','native damage/kill/win reward','claim of autonomous discovery of the known source tactic'],
        next_upper_knowledge=['success probability by starting spread/roster','steps to handover','health cost','failure conditions'],
        eventual_system_metric='Whole-game paired win rate after upper integration; not this skill admission score.',
        reference_files=files, numeric_thresholds='Proposed here from behavioral pattern, not fitted to confirmation outcomes; no claim of exact recovery of the historical controller.')
    save_json(OUT/'task_contract.json',contract)
    settings=dict(total_env_steps=BUDGET,seed=SEED,regime='pure_reflect',arch='flat',hidden_dim=128,
        lr=5e-4,lr_end=1e-4,clip_eps=.2,entropy_coef=.02,rollout_len=64,chunk_len=16,
        ppo_epochs=5,num_mini_batch=2,gamma=.99,gae_lambda=.95,save_every_updates=0,log_interval_updates=8)
    protected=sorted((ROOT/'paper_coev').glob('*.py'))+[ROOT/'baselines/BASELINE_LOCK.json',ROOT/'paper_coev/DELIVERY_C1.json']
    frozen={str(p.relative_to(ROOT)):sha(p) for p in protected if p.exists()}
    save_json(OUT/'protocol.json',dict(schema='skill-learning-diagnostic-v1',settings=settings,n_envs=N_ENVS,
        arms=['dense_goal','sparse_goal'],initialization='Identical fresh random recurrent model; no BC or rule weights',
        primary='Final deterministic skill success on common 48 cases; dense vs initial and dense vs sparse',
        secondary=['terminal distance','health retention','success duration'],training_seeds=1,
        metrics_note='Production learner battle_won/train_win_rate fields are compatibility aliases for skill success only.',
        evaluation_reset='RequestCreateGame/create_game+join_game seeded per case; exact initial hash required',
        panel_sha256=panel['sha256'],contract_sha256=sha(OUT/'task_contract.json'),
        source_sha256=sha(__file__),protected_source_hashes=frozen,api_calls=0,
        limits='One seed, fixed final checkpoint, diagnostic task panel only; no upper-loop or full QD validation.'))
    save_json(OUT/'cpu_checks.json',checks())
    print('PREPARED',json.dumps(stats),flush=True)


def evaluate(vec, checkpoint, name, panel):
    model,_=RecurrentCTDEActorCritic.load(checkpoint,DEVICE)
    runner=SinglePolicyRunner(model,vec.n_envs,DEVICE)
    for c in vec.parents: c.send(('eval_mode',None))
    for c in vec.parents: c.recv()
    records=[]; illegal=0
    tracepath=OUT/'evals'/f'{name}.jsonl.gz'
    tracepath.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(tracepath,'wt') as trace:
        for start in range(0,len(panel['cases']),vec.n_envs):
            batch=panel['cases'][start:start+vec.n_envs]
            for i,c in enumerate(batch): vec.parents[i].send(('eval_reset',(case_to_spec(c),True)))
            current={}; tasks={}; hashes={}
            for i,c in enumerate(batch):
                o,_,a,m=vec.parents[i].recv()
                current[i]=(o,a); tasks[i]=Task(o); hashes[i]=m['initial_state_hash']
                assert tasks[i].initial['max_distance'] > RADIUS
            runner.reset_envs(list(current),np.stack([tasks[i].observe(current[i][0]) for i in current]),np.stack([current[i][1] for i in current]))
            while current:
                ids=list(current)
                ob=np.stack([tasks[i].observe(current[i][0]) for i in ids])
                av=np.stack([current[i][1] for i in ids])
                actions=runner.act(ob,av,ids,deterministic=True)
                for k,i in enumerate(ids):
                    illegal+=int((av[k,np.arange(5),actions[k]]<.5).sum())
                    vec.parents[i].send(('step',[int(a) for a in actions[k]]))
                for k,i in enumerate(ids):
                    o,_,a,native_r,native_done,info=vec.parents[i].recv()
                    r,d,rec=tasks[i].advance(o,native_done,True)
                    trace.write(json.dumps(dict(case_id=batch[i]['case_id'],step=tasks[i].t,
                        obs_before=current[i][0].tolist(),avail_before=current[i][1].tolist(),
                        actions=actions[k].tolist(),obs_after=o.tolist(),task=rec,task_reward=r,
                        native_reward_ignored=float(native_r),native_done=bool(native_done)))+'\n')
                    if d:
                        records.append(dict(**rec,case_id=batch[i]['case_id'],seed=batch[i]['seed'],
                            initial_state_hash=hashes[i],strict_restart=True))
                        del current[i]
                    else: current[i]=(o,a)
    order={c['case_id']:i for i,c in enumerate(panel['cases'])}
    records.sort(key=lambda r:order[r['case_id']])
    successes=sum(r['skill_success'] for r in records); n=len(records)
    result=dict(name=name,n=n,skill_successes=successes,skill_success_rate=successes/n,
        ci95=wilson_ci(successes,n),mean_health=float(np.mean([r['health'] for r in records])),
        mean_distance=float(np.mean([r['mean_distance'] for r in records])),
        mean_max_distance=float(np.mean([r['max_distance'] for r in records])),
        mean_steps=float(np.mean([r['skill_steps'] for r in records])),
        successful_mean_steps=float(np.mean([r['skill_steps'] for r in records if r['skill_success']])) if successes else None,
        illegal_actions=illegal,episodes=records,checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),
        trace_sha256=sha(tracepath),metric='skill completion, not battle wins')
    assert illegal==0
    save_json(OUT/'evals'/f'{name}.json',result)
    print('SKILL_EVAL',name,successes,'/',n,'mean_distance',result['mean_distance'],flush=True)
    return result


def run():
    from baselines.resource_gate import require_idle, active_experiments
    protocol=json.loads((OUT/'protocol.json').read_text())
    assert sha(__file__)==protocol['source_sha256']
    assert sha(OUT/'task_contract.json')==protocol['contract_sha256']
    if (OUT/'started.json').exists(): raise RuntimeError('Already started; do not rerun in place')
    gate=require_idle()
    save_json(OUT/'started.json',dict(time=time.time(),gate=gate))
    panel=json.loads((OUT/'panel48.json').read_text())
    vec=None; evals={}; started=time.time()
    try:
        vec=SubprocSMACVecEnv(N_ENVS,regime='pure_reflect',base_seed=SEED)
        torch.manual_seed(SEED); np.random.seed(SEED)
        model=make_model(arch='flat',obs_dim=vec.obs_shape+5,state_dim=vec.state_shape+3,
                         n_agents=5,n_actions=11,hidden_dim=128)
        initial=OUT/'initial.pt'; model.save(initial,dict(initialization='fresh random',task_contract=sha(OUT/'task_contract.json')))
        save_json(OUT/'abi.json',dict(native_obs=vec.obs_shape,actor_obs=model.obs_dim,
                                    native_state=vec.state_shape,critic_state=model.state_dim))
        evals['initial']=evaluate(vec,initial,'initial',panel)
        vec.close(); vec=None
        for arm in protocol['arms']:
            vec=SubprocSMACVecEnv(N_ENVS,regime='pure_reflect',base_seed=SEED)
            wrapper=SkillVec(vec,arm=='dense_goal')
            trained=train_mappo_skill(wrapper,OUT/arm,arm,init_ckpt=initial,device=DEVICE,
                contract_meta=dict(task_contract=sha(OUT/'task_contract.json'),metric='skill_success_not_battle_win'),**protocol['settings'])
            save_json(OUT/arm/'skill_training.json',dict(steps=wrapper.steps,episodes=wrapper.records,
                illegal_actions=wrapper.illegal_actions,native_reward_ignored=wrapper.native_reward_ignored,
                actual_training_metric='skill success; legacy train_win_rate is a compatibility alias'))
            assert wrapper.steps==BUDGET and wrapper.illegal_actions==0
            evals[arm]=evaluate(vec,trained['ckpt_path'],arm,panel)
            vec.close(); vec=None
        pairs={}
        for a,b in itertools.combinations(evals,2):
            assert_paired(evals[a],evals[b])
            pairs[a+'__'+b]=exact_mcnemar([int(r['skill_success']) for r in evals[a]['episodes']],
                                        [int(r['skill_success']) for r in evals[b]['episodes']])
        changes=[p for p,h in protocol['protected_source_hashes'].items() if sha(ROOT/p)!=h]
        save_json(OUT/'summary.json',dict(status='complete',elapsed_s=time.time()-started,
            evaluations={k:{x:v for x,v in val.items() if x!='episodes'} for k,val in evals.items()},
            paired_skill_success=pairs,protected_source_changes=changes,
            native_training_steps=BUDGET*2,skill_evaluations=48*3,api_calls=0))
        assert not changes
    finally:
        if vec is not None: vec.close()
        save_json(OUT/'resource_receipt.json',dict(time=time.time(),state=active_experiments()))


if __name__=='__main__':
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    parser=argparse.ArgumentParser(); parser.add_argument('mode',choices=['prepare','run','checks'])
    args=parser.parse_args()
    if args.mode=='prepare': prepare()
    elif args.mode=='run': run()
    else: print(json.dumps(checks()))
