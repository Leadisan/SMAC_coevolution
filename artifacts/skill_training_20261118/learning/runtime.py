"""Native SC2 match. Base B plans and rules run on the legal team-visible payload."""
import copy
import hashlib
import json
import os
import random
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT/'SMAC_skills/sc2_skill_adapter')]
os.environ['SC2PATH'] = str(ROOT/'StarCraftII')
from absl import flags
from bridge import runner, skill_runtime
from bridge.config import public_brief
from bridge.environment import ReplayableEnv, audit_unit_balance
from bridge.feedback import action_feedback
from bridge.policy import build_request
from hierarchical_coevolution.runtime import PlanManager
from hierarchical_coevolution.study import FLAGS
from policy import features, load_json, sha

BASE = ROOT/'artifacts/coevolution_start_v2_20261116/plans/initial.json'

def health_ratio(unit):
    return unit['effective_health'] / (unit['max_health'] + unit['max_shield'])

def bind(payload, plan):
    s = payload['state']
    for aid, u in sorted(s['allies'].items()):
        if not u['alive'] or u['unit_type_id'] != 74 or u['weapon_cooldown_loops'] <= 8:
            continue
        if plan == 'injured' and health_ratio(u) > .8:
            continue
        relations = s['relations'][aid]
        candidates = sorted((v['distance'], int(k[1:])) for k, v in relations.items()
                            if v['smac_attack_available'])
        if candidates:
            return int(aid[1:]), candidates[0][1]
    return None

def payload_sha(payload):
    s = payload['state']
    keys = ('allies','visible_enemies','relations','previous_action_ids','game_loop')
    data = json.dumps({k:s[k] for k in keys},sort_keys=True,separators=(',',':')).encode()
    return hashlib.sha256(data).hexdigest()

class Match:
    def __init__(self, scenario, env_args, replay_dir, contract, policy=None, plan='old',
                 rng_seed=0):
        if plan not in ('rule','old','injured') or (plan != 'rule' and policy is None):
            raise ValueError('Unknown plan or missing policy')
        if not flags.FLAGS.is_parsed():
            flags.FLAGS(['stalker-option'])
        self.plan, self.policy, self.contract = plan, policy, contract
        self.rng = rng_seed if isinstance(rng_seed, np.random.Generator) else np.random.default_rng(rng_seed)
        self.scenario = scenario
        self.done, self.closed, self.steps, self.total, self.info = False, False, 0, 0., {}
        self.option = None
        self.invocations = 0
        self.previous = [0]*5
        self.env = ReplayableEnv(dict(copy.deepcopy(env_args),seed=scenario['sc2_seed'],replay_dir=str(replay_dir)))
        try:
            random.seed(scenario['sc2_seed'])
            np.random.seed(scenario['sc2_seed'])
            self.env.reset_record(scenario)
            self.env.env.scenario_brief = public_brief(env_args)
            self.data = self.env._controller.data()
            self.balance_audit = audit_unit_balance(self.env,self.data)
            self.initial_state_sha256 = runner.initial_state_digest(self.env)
            self.payload = build_request(self.env,self.data,'stalker-option',scenario['index']+1)
            args = runner.parser().parse_args(['run',*FLAGS,'--manifest',str(BASE.parents[1]/'development.json'),'--output-dir',str(replay_dir)])
            kwargs = skill_runtime.manager_configuration(args)['manager_kwargs']
            self.manager = PlanManager(skill_runtime.load_manager('current'),arm='B',plan=load_json(BASE),
                                       plan_sha256=sha(BASE),**kwargs)
        except BaseException:
            self.close()
            raise

    def step(self, deterministic=True):
        if self.done:
            raise RuntimeError('Episode already finished')
        env, before = self.env, self.payload
        masks = np.asarray([env.get_avail_agent_actions(i) for i in range(5)],bool)
        opportunity = bind(before,self.plan)
        entered = False
        if self.option is None and opportunity is not None:
            self.option = [*opportunity,0]
            self.invocations += 1
            entered = True
            if self.policy is not None:
                self.policy.reset()
        if not self.manager.active:
            self.manager.select('adaptive_focus_fire',posture='balanced')
        original, telemetry = self.manager.step(before,5)
        actions = list(original)
        option = self.option
        token = None
        owner = target = elapsed = None
        if option is not None:
            owner,target,elapsed = option
            if self.policy is not None:
                obs, state = features(env,before,owner,target,elapsed,self.previous,critic=not deterministic)
                action, logp, pre = self.policy.act(obs,masks[owner],self.rng,deterministic)
                actions[owner] = action
                if not deterministic:
                    token = dict(obs=obs.tolist(),state=state.tolist(),mask=masks[owner].tolist(),
                                 action=action,logp=logp,hidden=pre.tolist())
        actions = list(map(int,actions))
        assert all(masks[i,a] for i,a in enumerate(actions))
        self.manager.commit_final_actions(actions)
        loop = int(env._obs.observation.game_loop)
        before_hp = {u.tag:u.health for u in env.agents.values()}
        before_sh = {u.tag:u.shield for u in env.agents.values()}
        reward, terminated, info = env.step(actions)
        assert int(env._obs.observation.game_loop)-loop == 8
        feedback = action_feedback(env,loop)
        after = build_request(env,self.data,'stalker-option',self.scenario['index']+1,before_hp,
                              {f'u{i}':str(a) for i,a in enumerate(actions)},before_sh,feedback)
        self.steps += 1
        self.total += float(reward)
        self.info, self.done = info, bool(terminated)
        terminal = bool(terminated and (info['battle_won'] or info['dead_allies']==5 or info['dead_enemies']==5))
        time_limit = bool(terminated and not terminal)
        if time_limit and self.steps < env.episode_limit:
            raise RuntimeError('Unexpected non-combat termination')
        row = dict(step=self.steps,game_loop=loop,actions=actions,base_actions=list(map(int,original)),
                   masks=masks.astype(int).tolist(),before_sha256=payload_sha(before),eligible=opportunity,
                   owner=owner,target=target,started=entered,invocation=self.invocations if option else None,
                   elapsed=elapsed,base_skill=telemetry['coevolution']['choice'],reward_env=float(reward),
                   terminated=self.done,true_terminal=terminal,time_limit=time_limit,option_end=None,
                   native_submissions=[feedback['actors'][f'u{i}']['submission'] for i in range(5)],
                   native_response_mapping=feedback['response_mapping'],
                   native_response_codes=feedback['raw_response_results'],
                   observation_errors=sum(len(v['observation_errors']) for v in feedback['actors'].values())
                                      +len(feedback['unmatched_observation_errors']))
        if option is not None:
            aid, eid = f'u{owner}',f'e{target}'
            u, v = before['state']['allies'][aid],after['state']['allies'][aid]
            cd, post_cd = u['weapon_cooldown_loops'],v['weapon_cooldown_loops']
            legal = bool(masks[owner,6:].any())
            ready = cd<=8 and legal
            reset = bool(post_cd>max(0.,cd-8)+.5) if v['alive'] else None
            discharge = bool(ready and actions[owner]>=6 and reset is True)
            ready_term = int(discharge) - int(ready and reset is False)
            safety = -min(1.,max(0.,health_ratio(u)-health_ratio(v)))
            visible = eid in after['state']['visible_enemies']
            reason = ('owner_dead' if not v['alive'] else 'ready_attack_reset' if discharge
                      else 'target_visibility_lost' if not visible else 'battle_end' if terminal
                      else 'max_steps' if elapsed+1>=4 else None)
            row.update(owner_cd=cd,owner_cd_after=post_cd,owner_hp_before=health_ratio(u),
                       owner_hp_after=health_ratio(v),ready_opportunity=ready,legal_attack=legal,
                       owner_action=actions[owner],owner_rule_action=int(original[owner]),cooldown_reset=reset,
                       ready_attack_reset=discharge,bound_attack_reset=discharge and actions[owner]==6+target,
                       bound_target_visible_after=visible,scorable_ready=ready and reset is not None,
                       owner_alive_after=bool(v['alive']),component_ready=ready_term,component_safety=safety,
                       option_end=reason or ('time_limit' if time_limit else None))
            if token is not None:
                next_state = features(env,after,owner,target,elapsed+1,actions)[1]
                wr, ws = self.contract['weight_ready'],self.contract['weight_safety']
                token.update(next_state=next_state.tolist(), reward=float(reward)+wr*ready_term+ws*safety,
                             bootstrap=int(reason is None),trace=int(reason is None and not terminated),
                             new_segment=entered,weight_ready=wr,weight_safety=ws)
            if reason or terminated:
                self.option = None
            else:
                option[2] += 1
        self.payload,self.previous = after,actions
        return row,token

    def finish(self, replay_path):
        replay = Path(replay_path)
        replay.parent.mkdir(parents=True,exist_ok=True)
        with replay.open('xb') as stream:
            stream.write(self.env._controller.save_replay())
        outcome = runner.outcome(self.info,self.env) if self.done else 'budget_truncated'
        result = dict(scenario_sha256=self.scenario['sha256'],sc2_seed=self.scenario['sc2_seed'],
                      initial_state_sha256=self.initial_state_sha256,outcome=outcome,steps=self.steps,
                      reward=self.total,info=self.info,complete=self.done,replay=str(replay),
                      replay_sha256=sha(replay),invocations=self.invocations,balance_audit=self.balance_audit)
        self.close()
        return result

    def close(self):
        if not self.closed:
            self.env.close()
            self.closed = True
