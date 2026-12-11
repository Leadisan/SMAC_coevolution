"""Compile a frozen LLM plan into observable, bounded skill selections.

This first experiment changes only temporal whole-team skill selection. It does
not train lower executors, generate neural skills, or perform online LLM calls.
"""
import math
import statistics

FEATURES = {
    'alive_fraction': (0.0, 1.0),
    'mean_ally_hp': (0.0, 1.0),
    'min_ally_hp': (0.0, 1.0),
    'low_ally_fraction': (0.0, 1.0),
    'available_attack_fraction': (0.0, 1.0),
    'visible_enemy_count': (0.0, 5.0),
    'visible_hp_ratio': (0.0, 10.0),
    'ready_fraction': (0.0, 1.0),
}
CHOICES = {
    'adaptive_balanced': ('adaptive_focus_fire', 'balanced'),
    'adaptive_aggressive': ('adaptive_focus_fire', 'aggressive'),
    'adaptive_defensive': ('adaptive_focus_fire', 'defensive'),
    'focus_fire': ('focus_fire_budget', 'balanced'),
    'cover_retreat': ('cover_retreat', 'balanced'),
}
CONDITION_SCHEMA = {
    'type': 'object', 'additionalProperties': False,
    'properties': {'feature': {'type': 'string', 'enum': list(FEATURES)},
                   'op': {'type': 'string', 'enum': ['lt', 'le', 'gt', 'ge']},
                   'threshold': {'type': 'number'}},
    'required': ['feature', 'op', 'threshold'],
}
PLAN_SCHEMA = {
    'type': 'object', 'additionalProperties': False,
    'properties': {
        'schema_version': {'type': 'integer', 'enum': [1]},
        'scope': {'type': 'string', 'enum': ['compiled_team_skill_selector']},
        'rationale': {'type': 'string'},
        'rules': {'type': 'array', 'maxItems': 4, 'items': {
            'type': 'object', 'additionalProperties': False,
            'properties': {
                'all': {'type': 'array', 'minItems': 1, 'maxItems': 2,
                        'items': CONDITION_SCHEMA},
                'choice': {'type': 'string', 'enum': list(CHOICES)},
            }, 'required': ['all', 'choice']}},
        'default_choice': {'type': 'string', 'enum': list(CHOICES)},
    },
    'required': ['schema_version', 'scope', 'rationale', 'rules', 'default_choice'],
}


def validate_plan(plan):
    if not isinstance(plan, dict) or set(plan) != set(PLAN_SCHEMA['required']):
        raise ValueError('Unexpected plan fields')
    if type(plan['schema_version']) is not int or plan['schema_version'] != 1:
        raise ValueError('Unsupported schema')
    if plan['scope'] != 'compiled_team_skill_selector':
        raise ValueError('Wrong scope')
    if not isinstance(plan['rationale'], str) or not 1 <= len(plan['rationale']) <= 4000:
        raise ValueError('Missing or excessive rationale')
    if plan['default_choice'] not in CHOICES:
        raise ValueError('Unknown default choice')
    if not isinstance(plan['rules'], list) or len(plan['rules']) > 4:
        raise ValueError('Too many rules')
    for rule in plan['rules']:
        if not isinstance(rule, dict) or set(rule) != {'all', 'choice'} or rule['choice'] not in CHOICES:
            raise ValueError('Invalid rule')
        if not isinstance(rule['all'], list) or not 1 <= len(rule['all']) <= 2:
            raise ValueError('Invalid conditions')
        for c in rule['all']:
            if not isinstance(c, dict) or set(c) != {'feature', 'op', 'threshold'}:
                raise ValueError('Invalid condition')
            if c['feature'] not in FEATURES or c['op'] not in ('lt', 'le', 'gt', 'ge'):
                raise ValueError('Unknown observable condition')
            v = c['threshold']
            lo, hi = FEATURES[c['feature']]
            if type(v) not in (int, float) or not math.isfinite(v) or not lo <= v <= hi:
                raise ValueError('Threshold outside feature range')
    return plan


def observable_features(payload, n_agents):
    state = payload['state']
    allies = [u for u in state['allies'].values() if u['alive']]
    enemies = list(state['visible_enemies'].values())
    def hp(u):
        return (u['health'] + u['shield']) / max(1, u['max_health'] + u['max_shield'])
    health = [hp(u) for u in allies]
    count = max(1, len(allies))
    x = {
        'alive_fraction': len(allies) / n_agents,
        'mean_ally_hp': statistics.mean(health) if health else 0.0,
        'min_ally_hp': min(health, default=0.0),
        'low_ally_fraction': sum(h < .3 for h in health) / count,
        'available_attack_fraction': sum(any(int(a) >= 6 for a in q['criteria'])
                                         for q in payload['questions'].values()) / count,
        'visible_enemy_count': len(enemies),
        'visible_hp_ratio': min(10.0, sum(u['health'] + u['shield'] for u in allies) /
                                max(1, sum(u['health'] + u['shield'] for u in enemies))),
        'ready_fraction': sum(bool(u['weapon_ready']) for u in allies) / count,
    }
    for k, v in x.items():
        lo, hi = FEATURES[k]
        if not math.isfinite(v) or not lo <= v <= hi + 1e-6:
            raise ValueError(f'Invalid visible feature {k}: {v}')
    return x


def choose(plan, features):
    compare = {'lt': lambda a,b: a < b, 'le': lambda a,b: a <= b,
               'gt': lambda a,b: a > b, 'ge': lambda a,b: a >= b}
    for i, rule in enumerate(plan['rules']):
        if all(compare[c['op']](features[c['feature']], c['threshold']) for c in rule['all']):
            return rule['choice'], i
    return plan['default_choice'], -1


class PlanManager:
    """Delegate unchanged execution and state to an original SkillManager."""
    def __init__(self, base_cls, *, arm, plan=None, plan_sha256=None, **kwargs):
        self.manager = base_cls(**kwargs)
        self.arm = arm
        self.plan = validate_plan(plan) if plan is not None else None
        self.plan_sha256 = plan_sha256
        self.pending = False
        self.choice = 'adaptive_balanced'
        self.rule_index = -1

    def __getattr__(self, name):
        return getattr(self.manager, name)

    def reset(self):
        self.manager.reset()
        self.pending = False
        self.choice, self.rule_index = 'adaptive_balanced', -1

    def select(self, skill, priority_target=None, posture=None):
        self.pending = True
        if self.plan is None:
            self.manager.select(skill, priority_target=priority_target, posture=posture)

    def step(self, payload, n_agents):
        boundary = self.pending
        x = observable_features(payload, n_agents)
        if boundary and self.plan is not None:
            self.choice, self.rule_index = choose(self.plan, x)
            skill, posture = CHOICES[self.choice]
            self.manager.select(skill, posture=posture)
        self.pending = False
        actions, telemetry = self.manager.step(payload, n_agents)
        telemetry['coevolution'] = {
            'arm': self.arm, 'decision_boundary': boundary,
            'choice': self.choice, 'selected_skill': self.manager.current_skill,
            'posture': self.manager.posture, 'features': x,
            'rule_index': self.rule_index, 'plan_sha256': self.plan_sha256,
            'online_llm_calls': 0, 'executor_trained': False,
        }
        return actions, telemetry
