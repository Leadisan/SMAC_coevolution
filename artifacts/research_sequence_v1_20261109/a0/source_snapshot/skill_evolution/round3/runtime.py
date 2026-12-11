"""Bounded event-triggered behavior packages with actual allocator-history commits."""
from __future__ import annotations
import copy
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from skill_evolution import pilot as p
from skill_evolution.round3 import executors

CANDIDATES = ('cooldown_kite', 'shot_commit', 'precision_volley')
MAX_ACTIVATIONS, MAX_SLOTS, GAP = 3, 4, 2
BASE = p.BASE_MANAGER
MODULE = sys.modules[BASE.__module__]
ALLOCATOR = MODULE.allocate_adaptive_focus_fire


def legal(payload, actions, n):
    return (isinstance(actions,list) and len(actions)==n
        and all(type(a) is int and (str(a) in payload['questions'][f'u{i}']['criteria']
                if f'u{i}' in payload['questions'] else a==0) for i,a in enumerate(actions)))


def features(state, baseline, proposed, controlled):
    allies = [u for u in state['allies'].values() if u['alive']]
    units = [state['allies'][a] for a in controlled]
    hp = lambda u: (u['health']+u['shield'])/max(1,u['max_health']+u['max_shield'])
    x = {'mean_ally_hp':statistics.mean(hp(u) for u in allies),
         'affected_hp_min':min(hp(u) for u in units),
         'affected_cooldown_windows_mean':statistics.mean(u['weapon_cooldown_loops']/state['step_mul'] for u in units),
         'living_allies':len(allies),'visible_enemies':len(state['visible_enemies']),
         'controlled_count':len(units),
         'changed_count':sum(a!=b for a,b in zip(baseline['actions'],proposed['actions'])),
         'base_retreat_count':len(baseline['retreat_units']),
         'all_in':int(baseline['all_in']), 'elapsed_steps':state['game_loop']/state['step_mul']}
    assert all(math.isfinite(v) for v in x.values())
    return x


class Manager:
    def __init__(self, *, arm, **kwargs):
        if arm not in ('base',*CANDIDATES):
            raise ValueError(arm)
        self.manager = BASE(**kwargs)
        self.arm = arm
        assert self.manager.race_profile == 'off'
        assert self.manager.unit_value_params['mode'] == 'off'
        assert not self.manager._spatial_features_enabled()
        assert {k for k,v in self.manager.combat_params.items() if v is True} == {
            'window_fire','range_preserving_move','target_scoring'}
        self._reset_router()

    def __getattr__(self,name):
        return getattr(self.manager,name)

    def _reset_router(self):
        self.plan = None
        self.activation_count = 0
        self.slot = 0
        self.step_index = 0
        self.next_allowed = 0
        self.last_slot_step = None

    def reset(self):
        self.manager.reset()
        self._reset_router()

    def step(self,payload,n_agents):
        if MODULE.allocate_adaptive_focus_fire is not ALLOCATOR:
            raise RuntimeError('Concurrent or nested allocator interception')
        memory = p.digest({k:v for k,v in vars(self.manager).items() if k!='stats'})
        traces=[]
        def allocate(state,n,**kwargs):
            baseline = ALLOCATOR(state,n,**kwargs)
            proposals, raw = {},{}
            for cid in CANDIDATES:
                proposal = executors.propose(cid,state,baseline,kwargs)
                if proposal['eligible']:
                    proposed,plan = proposal['result'],proposal['plan']
                    if not legal(payload,proposed['actions'],n) or proposed['actions']==baseline['actions']:
                        raise RuntimeError('An eligible proposal must have a legal real action difference')
                    controlled = plan['controlled_units']
                    proposals[cid] = {'actions':list(proposed['actions']),
                        'controlled_units':list(controlled),
                        'features':features(state,baseline,proposed,controlled),
                        'facts':proposal['facts']}
                    raw[cid] = proposal
            result, window, end = baseline,None,None
            chosen = None
            if self.plan is not None:
                active = executors.propose(self.arm,state,baseline,kwargs,self.plan)
                if active['done']:
                    end = {'activation_id':self.activation_count,
                           'reason':active.get('end_reason',active['facts'].get('reason','executor_completed')),
                           'facts':active['facts']}
                    self.plan = None
                    self.next_allowed = self.last_slot_step+GAP+1
                else:
                    chosen = active
            elif (self.arm in raw and self.activation_count<MAX_ACTIVATIONS
                    and self.step_index>=self.next_allowed):
                chosen = raw[self.arm]
                self.activation_count+=1
                self.slot=0
            if chosen is not None:
                result = chosen['result']
                self.plan = copy.deepcopy(chosen['plan'])
                self.slot+=1
                self.last_slot_step=self.step_index
                window={'candidate_id':self.arm,'activation_id':self.activation_count,
                    'slot':self.slot,'max_slots':MAX_SLOTS,
                    'controlled_units':list(self.plan['controlled_units']),
                    'baseline_actions':list(baseline['actions']),
                    'selected_actions':list(result['actions']),
                    'changed_units':[f'u{i}' for i,(a,b) in enumerate(zip(baseline['actions'],result['actions'])) if a!=b],
                    'execution_facts':chosen['facts']}
                if self.slot>=MAX_SLOTS:
                    end={'activation_id':self.activation_count,'reason':'round3_slot_cap'}
                    self.plan=None
                    self.next_allowed=self.step_index+GAP+1
            traces.append({'proposals':proposals,'memory_sha256':memory,
                'selected_now':self.arm if window else 'BASE', 'window':window,'window_end':end,
                'activation_count':self.activation_count})
            if not legal(payload,result['actions'],n):
                raise RuntimeError('Illegal selected round3 actions')
            return result
        MODULE.allocate_adaptive_focus_fire=allocate
        try:
            actions,telemetry=self.manager.step(payload,n_agents)
        finally:
            MODULE.allocate_adaptive_focus_fire=ALLOCATOR
        if len(traces)!=1:
            raise RuntimeError('Expected exactly one adaptive allocation')
        telemetry['round3_router']=traces[0]
        self.step_index+=1
        return actions,telemetry
