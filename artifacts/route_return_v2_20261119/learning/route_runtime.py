"""Public route observations, frozen reference rules and a trainable direction head."""
from pathlib import Path
import math
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PHASE = ROOT / 'artifacts/phase_return_20261118'
sys.path[:0] = [str(PHASE / 'learning'), str(PHASE / 'routes')]
from phase_runtime import BASE, BASE_CHECKPOINT, BASE_POLICY, BASE_SHA, ORIGINAL, PhaseMatch, PhasePolicy, bind
from policy import load_json, sha
from route_metric import prior, route_decision
from current.skills.movement_scoring import engagement_reach, predicted_move

FEATURE_DIM = 52
ACTIONS = 11
KIND = 'stalker_return_route_residual_v2'


def route_inputs(payload, owner, target):
    actor, enemy = f'u{owner}', f'e{target}'
    state = payload['state']
    legal, stand, coverage, lower, _ = prior.opportunities(payload, actor)
    reach = engagement_reach(state, actor, enemy)
    relation = state['relations'][actor].get(enemy, {})
    known_enemy = (enemy in state['visible_enemies'] and reach is not None
                   and relation.get('smac_attack_distance_limit') is not None
                   and relation.get('weapon_range_status') in ('in_range', 'out_of_range'))
    margins = {}
    for action in legal:
        if not known_enemy or coverage[action] is None:
            margins[action] = None
        else:
            endpoint = predicted_move(state, actor, action)['destination']
            margins[action] = reach - math.dist(endpoint, state['visible_enemies'][enemy]['position'])
    return dict(standing=stand, projected=coverage, lower=lower, margins=margins)


def direction_features(inputs):
    values = []
    for direction in range(2, 6):
        predicted = inputs['projected'].get(direction)
        margin = inputs['margins'].get(direction)
        values.extend((int(direction in inputs['lower']), int(predicted is not None),
                       0 if predicted is None else predicted / 5,
                       int(margin is not None), 0 if margin is None else np.clip(margin / 4, -1, 1)))
    return np.asarray(values, np.float32)


def rule_choice(inputs, walker_logits, strong):
    lower = inputs['lower']
    minimum = min(inputs['projected'][a] for a in lower)
    tied = [a for a in lower if inputs['projected'][a] == minimum]
    if strong and all(inputs['margins'][a] is not None for a in tied):
        retaining = [a for a in tied if inputs['margins'][a] >= 0]
        if retaining:
            tied = retaining
    return min(tied, key=lambda a: (-walker_logits[a], a))


class RoutePolicy(PhasePolicy):
    def __init__(self, mode='parent', parameters=None):
        super().__init__()
        self.mode = mode
        if mode == 'learned':
            assert parameters['base_sha256'] == BASE_SHA and parameters['kind'] == KIND
            self.weight = np.asarray(parameters['weight'], np.float32)
            self.bias = np.asarray(parameters['bias'], np.float32)
            assert self.weight.shape == (ACTIONS, FEATURE_DIM) and self.bias.shape == (ACTIONS,)
            assert np.isfinite(self.weight).all() and np.isfinite(self.bias).all()
        else:
            assert mode in ('parent', 'heuristic', 'strong') and parameters is None

    @classmethod
    def load(cls, path):
        return cls('learned', load_json(path))

    @classmethod
    def heuristic(cls):
        return cls('heuristic')

    @classmethod
    def strong(cls):
        return cls('strong')

    def act(self, obs, mask, rng, deterministic):
        walker, logp, hidden_before = super().act(obs, mask, rng, True)
        state = self.last
        immediate = state['eligible']
        reference = state['bound'] if immediate else walker
        action = reference
        if immediate:
            state['final_bound_probability'] = 1.
            logp = 0.
        inputs = self.inputs
        lower = inputs['lower']
        permitted = self.cd > 8 and not self.prior_accepted_move and bool(lower)
        compete = permitted and len(lower) >= 2
        chosen_rule = None
        prior_logits = state['base_logits'].copy()
        features = np.concatenate([state['hidden'], direction_features(inputs)])
        if permitted:
            assert not immediate and all(mask[a] for a in lower)
            chosen_rule = rule_choice(inputs, state['base_logits'], strong=self.mode != 'heuristic')
            if self.mode != 'parent':
                action = chosen_rule
                logp = 0.
            if self.mode == 'learned' and compete:
                # Zero residual deploys the strong rule exactly; finite stochastic
                # scores preserve every legal action while collecting PPO rollouts.
                raw = state['base_logits']
                prior_logits = .25 * np.clip(raw - raw[mask].max(), -2., 0.)
                prior_logits[lower] += 1.
                prior_logits[chosen_rule] += 2.
                logits = np.where(mask, prior_logits + self.weight @ features + self.bias, -1e9)
                probs = np.exp((logits - logits.max()).astype(np.float64))
                probs /= probs.sum()
                action = int(np.argmax(logits)) if deterministic else int(rng.choice(ACTIONS, p=probs))
                logp = float(np.log(probs[action]))
        state.update(used=immediate, permitted=permitted, compete=compete, rule_choice=chosen_rule,
                     reference_action=reference, route_features=features, route_prior_logits=prior_logits)
        return action, logp, hidden_before


class RouteMatch(PhaseMatch):
    def step(self, deterministic=True):
        before = self.payload
        assignment = self.option[:2] if self.option is not None else bind(before, self.plan)
        inputs = dict(standing=None, projected={}, lower=[], margins={})
        if assignment is not None and self.policy is not None:
            owner, target = assignment
            if before['state']['allies'][f'u{owner}']['weapon_cooldown_loops'] > 8:
                inputs = route_inputs(before, owner, target)
            self.policy.inputs = inputs
        row, token = super().step(deterministic)
        row.update(route=route_decision(before, self.payload, row), route_eligible=False,
                   route_used=False, trainable_competition=False, route_rule_choice=None,
                   route_phase_pre_move=False, return_eligible=False, route_lower_moves=[],
                   route_target_margin=inputs['margins'])
        if row['owner'] is not None and self.policy is not None:
            state = self.policy.last
            row.update(route_eligible=state['permitted'], route_used=state['permitted'] and self.policy.mode != 'parent',
                       trainable_competition=state['compete'], route_rule_choice=state['rule_choice'],
                       owner_reference_action=state['reference_action'], return_eligible=state['eligible'],
                       route_phase_pre_move=not row['phase_prior_accepted_move'], route_lower_moves=inputs['lower'])
            if row['route']:
                assert row['route']['lower_moves'] == inputs['lower']
            if not row['route_used']:
                assert row['owner_action'] == row['owner_reference_action']
            if token is not None:
                token.update(route_features=state['route_features'].tolist(), route_prior_logits=state['route_prior_logits'].tolist(),
                             trainable_competition=state['compete'])
        return row, token
