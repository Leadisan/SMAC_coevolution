"""Serial native-SC2 sampler. Only actual primitive-option transitions train PPO."""
import copy
import json
import os
from pathlib import Path
import random
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'SMAC_skills/sc2_skill_adapter')]
from absl import flags
from bridge import runner, skill_runtime
from bridge.config import public_brief
from bridge.environment import ReplayableEnv, audit_unit_balance
from bridge.feedback import action_feedback
from bridge.policy import build_request
from hierarchical_coevolution.study import FLAGS, read, write
from .contract import bind_option, inputs, option_end, reward_components


class Sampler:
    def __init__(self, manifest, output, seed, arm, weights):
        self.manifest, self.output = manifest, Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        (self.output/'replays').mkdir()
        write(self.output/'manifest.json',manifest)
        self.events=(self.output/'events.jsonl').open('x')
        self.seed,self.arm,self.weights=seed,arm,weights
        self.rng=np.random.default_rng(seed)
        self.env=None
        self.episode_id=0
        self.env_steps=0
        self.episodes=[]
        self.option=None
        self.option_used=False
        self.failure=None
        if not flags.FLAGS.is_parsed(): flags.FLAGS(['lower-learning'])
        os.environ['SC2PATH']=str(ROOT/'StarCraftII')
        args=runner.parser().parse_args(['run',*FLAGS,'--manifest',str(self.output/'manifest.json'),
                                       '--output-dir',str(self.output)])
        self.manager_config=skill_runtime.manager_configuration(args)
        self.manager_class=skill_runtime.load_manager('current')

    def emit(self,kind,**data):
        self.events.write(json.dumps({'event':kind,**data},ensure_ascii=False,allow_nan=False)+'\n')
        self.events.flush()

    def start_episode(self):
        if self.env is not None: raise RuntimeError('Previous episode still running')
        scenario=self.manifest['episodes'][self.episode_id]
        self.episode_id+=1
        self.scenario=scenario
        config=copy.deepcopy(self.manifest['env_args'])
        config.update(seed=scenario['sc2_seed'],replay_dir=str(self.output/'replays'))
        random.seed(scenario['sc2_seed']); np.random.seed(scenario['sc2_seed'])
        self.env=ReplayableEnv(config)
        self.env.reset_record(scenario)
        self.env.env.scenario_brief=public_brief(config)
        self.data=self.env._controller.data()
        audit=audit_unit_balance(self.env,self.data)
        self.initial_digest=runner.initial_state_digest(self.env)
        self.payload=build_request(self.env,self.data,'lower-policy',self.episode_id)
        self.previous=[0]*self.env.n_agents
        self.manager=self.manager_class(**self.manager_config['manager_kwargs'])
        self.option=None; self.option_used=False
        self.episode_steps=0; self.episode_reward=0.; self.option_steps=0
        self.started=time.monotonic()
        self.emit('episode_started',episode_id=self.episode_id,scenario_sha256=scenario['sha256'],
                  initial_state_sha256=self.initial_digest,balance_audit=audit)

    def dimensions(self):
        if self.env is None: self.start_episode()
        obs,critic=inputs(self.env,self.payload,None,self.previous)
        return {'obs_dim':obs.shape[1],'state_dim':len(critic),'n_actions':self.env.n_actions,
                'n_agents':self.env.n_agents}

    def finish_episode(self,info,partial=False):
        replay=self.output/'replays'/f'episode-{self.episode_id:04d}.SC2Replay'
        replay.write_bytes(self.env._controller.save_replay())
        record={'episode_id':self.episode_id,'scenario_sha256':self.scenario['sha256'],
                'initial_state_sha256':self.initial_digest,'steps':self.episode_steps,
                'reward':self.episode_reward,'option_steps':self.option_steps,
                'outcome':'budget_truncated' if partial else runner.outcome(info,self.env),
                'complete':not partial,'info':info,'replay':str(replay),
                'wall_seconds':time.monotonic()-self.started}
        self.episodes.append(record)
        self.emit('episode_completed' if not partial else 'episode_budget_truncated',**record)
        self.env.close(); self.env=None

    def step(self,policy,deterministic=False,rollout_cut=False):
        if self.env is None: self.start_episode()
        env=self.env; before=self.payload
        if policy is not None and not self.option_used:
            self.option=bind_option(before)
            if self.option: self.option_used=True
        active=self.option is not None
        bound=copy.deepcopy(self.option)
        mask=[env.get_avail_agent_actions(i) for i in range(env.n_agents)]
        if active:
            obs,critic=inputs(env,before,self.option,self.previous)
            actions,logp,value=policy.act(obs,critic,mask,self.rng,deterministic)
        else:
            if not self.manager.active: self.manager.select('adaptive_focus_fire',posture='balanced')
            actions,_=self.manager.step(before,env.n_agents)
            self.manager.commit_final_actions(actions)
        if len(actions)!=env.n_agents or any(type(a) is not int or a<0 or a>=env.n_actions or not mask[i][a]
                                               for i,a in enumerate(actions)):
            raise ValueError('Illegal primitive action')
        loop=int(env._obs.observation.game_loop)
        health={u.tag:u.health for u in env.agents.values()}
        shields={u.tag:u.shield for u in env.agents.values()}
        reward,terminated,info=env.step(actions)
        self.env_steps+=1; self.episode_steps+=1; self.episode_reward+=float(reward)
        if int(env._obs.observation.game_loop)-loop!=8: raise ValueError('Unexpected SC2 cadence')
        feedback=action_feedback(env,loop)
        after=build_request(env,self.data,'lower-policy',self.episode_id,health,
                            {f'u{i}':str(a) for i,a in enumerate(actions)},shields,feedback)
        # SMAC omits info.episode_limit when continuing_episode=False.
        true_terminal=bool(terminated and (info.get('battle_won') or info['dead_allies']==env.n_agents
                                           or info['dead_enemies']==env.n_enemies))
        time_limit=bool(terminated and not true_terminal)
        if time_limit and env._episode_steps<env.episode_limit: raise ValueError('Unknown termination')
        collection={'env_step':self.env_steps,'episode_id':self.episode_id,'actions':actions,
                    'option_active':active,'true_terminal':true_terminal,'time_limit':time_limit,
                    'terminated':bool(terminated),'info':info,'episode_limit':env.episode_limit,
                    'episode_steps':self.episode_steps}
        transition=None; reason=None
        if active:
            self.option_steps+=1
            components=reward_components(before,after,self.option,actions)
            aux=sum(self.weights[k]*v for k,v in components.items())
            self.option['elapsed']+=1
            reason=option_end(self.option,after,true_terminal)
            _,next_critic=inputs(env,after,self.option,actions)
            transition={'obs':obs.tolist(),'critic_obs':critic.tolist(),'avail_actions':mask,
                        'actions':actions,'old_log_probs':logp,'old_value':value,
                        'actor_active':[bool(before['state']['allies'][f'u{i}']['alive']) for i in range(env.n_agents)],
                        'reward_env':float(reward),'reward_aux':aux,'reward':float(reward)+aux,
                        'next_critic_obs':next_critic.tolist(),'bootstrap_mask':int(reason is None),
                        'trace_mask':int(reason is None and not terminated and not rollout_cut),
                        'episode_id':self.episode_id,'env_step':self.env_steps,
                        'option_id':f'episode-{self.episode_id}-option-1','option_before':bound,
                        'before_payload':before,'after_payload':after,'reward_components':components,
                        'true_terminal':true_terminal,'time_limit':time_limit,'rollout_cut':rollout_cut,
                        'option_end_reason':reason}
        self.emit('env_step',**collection,reward_env=float(reward),option_before=bound,
                  option_end_reason=reason,policy_version=policy.version if active else None,
                  checkpoint_sha256=policy.checkpoint_sha256 if active else None)
        self.payload=after; self.previous=actions
        if reason:
            self.option=None
            # Explicit handoff: avoid treating the option's actions as rule-executor history.
            self.manager=self.manager_class(**self.manager_config['manager_kwargs'])
        if terminated: self.finish_episode(info)
        return collection,transition

    def collect(self,policy,count):
        collection,transitions=[],[]
        for i in range(count):
            row,transition=self.step(policy,rollout_cut=i==count-1)
            collection.append(row)
            if transition: transitions.append(transition)
        return {'schema_version':1,'seed':self.seed,'arm':self.arm,'policy_version':policy.version,
                'checkpoint_sha256':policy.checkpoint_sha256,'env_steps':count,
                'collection_steps':collection,'transitions':transitions}

    def evaluate(self,policy):
        while len(self.episodes)<len(self.manifest['episodes']): self.step(policy,deterministic=True)

    def close(self,error=None):
        try:
            if self.env is not None:
                if error is None: self.finish_episode({},partial=True)
                else: self.env.close(); self.env=None
        finally:
            self.failure=error
            write(self.output/'episodes.json',self.episodes)
            complete=[e for e in self.episodes if e['complete']]
            write(self.output/'summary.json',{'status':'failed' if error else 'complete','error':error,
                    'env_steps':self.env_steps,'completed_episodes':len(complete),
                    'partial_episodes':len(self.episodes)-len(complete),
                    'wins':sum(e['outcome']=='win' for e in complete),
                    'option_steps':sum(e['option_steps'] for e in self.episodes),
                    'seed':self.seed,'arm':self.arm})
            self.events.close()
