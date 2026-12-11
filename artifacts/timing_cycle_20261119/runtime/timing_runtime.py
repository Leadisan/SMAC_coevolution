"""Native timing intervention at the frozen SC2 skill's admission boundary."""
import hashlib
import json
import math
import operator
import sys
from pathlib import Path
from types import FunctionType

ROOT = Path(__file__).resolve().parents[3]
DIRECTION = ROOT / 'artifacts/direction_only_20261119'
CONTRACT = ROOT / 'artifacts/skill_training_20261118/model/contract.json'
sys.path.insert(0, str(DIRECTION / 'learning'))
from direction_pair_runtime import RouteMatch, RoutePolicy, old
from direction_runtime import public_positions
from phase_runtime import Match, bind, digest
from runtime import health_ratio, payload_sha
from current.skills.movement_scoring import engagement_reach

FEATURES = ('cd_loops', 'ready_in_steps', 'hp_ratio', 'target_distance', 'range_slack',
            'standing_cover', 'n_lower_routes', 'best_cover_gain',
            'ally_can_attack_target', 'ally_ready_on_target')
OPS = {'lt': operator.lt, 'le': operator.le, 'eq': operator.eq,
       'ge': operator.ge, 'gt': operator.gt}

def read(path):
    return json.loads(Path(path).read_text())

def make_policy(library, seed=172):
    if library.upper() == 'K0':
        return RoutePolicy.strong()
    if library.upper() != 'K1' or seed not in (171, 172, 173):
        raise ValueError((library, seed))
    checkpoint = DIRECTION / 'learning/round_002/revised' / f'seed-{seed}/policy.json'
    table = read(DIRECTION / 'evaluation/rounds/002/models.json')['policies']
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == table[f'revised_{seed}']
    return RoutePolicy.load(checkpoint)

def compile_timing(timing):
    if timing is None:
        return ()
    clauses = timing['clauses']
    if not isinstance(clauses, list):
        raise ValueError('clauses must be a list')
    compiled = []
    for clause in clauses:
        feature, op, threshold = clause['feature'], clause['op'], clause['threshold']
        if feature not in FEATURES or op not in OPS or not math.isfinite(threshold):
            raise ValueError(f'invalid timing condition {clause}')
        compiled.append((feature, OPS[op], float(threshold)))
    return tuple(compiled)

def matches_timing(features, compiled):
    return bool(compiled) and all(features[k] is not None and op(features[k], value)
                                  for k, op, value in compiled)

def visible_features(payload, pair):
    state = payload['state']
    owner, target = pair
    aid, eid = f'u{owner}', f'e{target}'
    unit = state['allies'][aid]
    relation = state['relations'][aid][eid]
    cd = unit['weapon_cooldown_loops']
    reach = engagement_reach(state, aid, eid)
    distance = relation['distance']
    route = old.route_inputs(payload, owner, target)
    standing = route['standing']
    known_coverage = [v for v in route['projected'].values() if v is not None]
    mates = [u for i, u in state['allies'].items() if i != aid and u['alive']
             and state['relations'][i].get(eid, {}).get('smac_attack_available')]
    return dict(cd_loops=cd, ready_in_steps=math.ceil(cd/state['step_mul']),
                hp_ratio=health_ratio(unit), target_distance=distance,
                range_slack=reach-distance if reach is not None else None,
                standing_cover=standing, n_lower_routes=len(route['lower']),
                best_cover_gain=max(0,standing-min(known_coverage)) if standing is not None and known_coverage else None,
                ally_can_attack_target=len(mates),
                ally_ready_on_target=sum(u['weapon_cooldown_loops'] <= state['step_mul'] for u in mates))

def clean(value):
    if isinstance(value, dict):
        return {str(k):clean(v) for k,v in value.items() if k != 'unit_value_evaluation_ms'}
    if isinstance(value, (tuple,list)):
        return [clean(v) for v in value]
    if isinstance(value, set):
        return sorted(clean(v) for v in value)
    return value

def checksum(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()

def memory_key(manager):
    outer = {k:v for k,v in vars(manager).items() if k != 'manager'}
    return checksum(clean([outer, vars(manager.manager)]))

# The archived adapter has no binding hook. Use the exact native transition with
# an isolated function namespace on a deferred frame. No global patching, cloned
# state, fabricated observation, or pre-execution of the original controller.
_RULE_FRAME = FunctionType(Match.step.__code__, dict(Match.step.__globals__, bind=lambda *_: None),
                           name='native_rule_frame', argdefs=Match.step.__defaults__)
assert not Match.step.__code__.co_freevars

class TimingMatch(RouteMatch):
    def __init__(self, *args, timing=None, force_at=None, **kwargs):
        self._gate = compile_timing(timing)
        if force_at is not None and (type(force_at) is not int or force_at <= 0 or self._gate):
            raise ValueError('force_at is a positive 1-based step in an otherwise immediate plan')
        self.force_at = force_at
        self.pending = None
        super().__init__(*args, **kwargs)
        if self.plan != 'injured':
            self.close()
            raise ValueError('this timing study freezes the injured binding plan')
        self._audit = self._state()

    def _state(self):
        return dict(observation=payload_sha(self.payload), manager=memory_key(self.manager),
                    hidden=digest(self.policy.base.hidden), accepted_move=bool(self.accepted_move),
                    previous_actions=list(self.previous), active=list(self.option) if self.option else None,
                    previous_public=checksum(self.previous_public), invocations=self.invocations,
                    pending=dict(self.pending) if self.pending is not None else None,
                    rng=checksum(self.rng.bit_generator.state))

    def peek_timing(self):
        bound = bind(self.payload, self.plan) if self.option is None else None
        pair = list(bound) if bound is not None else None
        return dict(step=self.steps+1, pair=pair, opportunity=pair is not None,
                    choice_eligible=pair is not None and self.pending is None,
                    features=visible_features(self.payload,pair) if pair is not None else {})

    def _recheck(self, offer):
        if self.pending is None:
            return None
        record = dict(self.pending)
        state = self.payload['state']
        old = record['pair']
        aid, eid = f'u{old[0]}', f'e{old[1]}'
        unit = state['allies'][aid]
        target = state['visible_enemies'].get(eid, {})
        same_owner = unit['tag'] == record['owner_tag']
        same_target = target.get('tag') == record['target_tag']
        reasons = []
        if not unit['alive'] or not same_owner: reasons.append('owner_lost')
        if unit['alive'] and unit['weapon_cooldown_loops'] <= 8: reasons.append('cooldown_ready')
        if unit['alive'] and health_ratio(unit) > .8: reasons.append('owner_above_hp_gate')
        if not same_target: reasons.append('target_lost_from_view')
        if not state['relations'].get(aid,{}).get(eid,{}).get('smac_attack_available'):
            reasons.append('target_attack_unavailable')
        if old == offer and same_owner and same_target:
            assert not reasons
            status = 'same_pair_started'
        elif offer is None:
            status = 'no_binding'
        else:
            status = 'new_pair_started'
        record.update(status=status, new_pair=offer, original_reasons=reasons,
                      original_still_eligible=not bool(reasons))
        return record

    def step(self, deterministic=True):
        before = self.payload
        peek = self.peek_timing()
        pair = peek['pair']
        previous_state = self._audit
        recheck = self._recheck(pair)
        self.pending = None
        deferred = peek['choice_eligible'] and (self.force_at == peek['step'] or
                                                matches_timing(peek['features'], self._gate))
        if deferred:
            owner, target = pair
            state = before['state']
            self.pending = dict(source_step=peek['step'], pair=pair,
                                owner_tag=state['allies'][f'u{owner}']['tag'],
                                target_tag=state['visible_enemies'][f'e{target}']['tag'])
            self.accepted_move = False
            row, token = _RULE_FRAME(self, deterministic)
            self.previous_public = public_positions(before)
            row.update(phase_eligible=False,phase_used=False,phase_prior_accepted_move=False,
                       route=None,route_eligible=False,route_used=False,trainable_competition=False,
                       route_rule_choice=None,route_phase_pre_move=False,return_eligible=False,
                       route_lower_moves=[],route_target_margin={},movement_reference_action=None,
                       direction_gate=False,direction_allowed=[],direction_changed=False,direction_scores={})
            assert not row['started'] and row['owner'] is None and self.option is None
            assert row['actions'] == row['base_actions'] and self.invocations == previous_state['invocations']
            assert digest(self.policy.base.hidden) == previous_state['hidden']
            if self.done:
                recheck = dict(self.pending, status='episode_ended_before_recheck', new_pair=None,
                               original_reasons=['episode_ended'], original_still_eligible=None)
                self.pending = None
        else:
            row, token = super().step(deterministic)
            assert bool(row['started']) == peek['opportunity']
            if row['started']:
                assert pair == [row['owner'],row['target']]
        self._audit = self._state()
        assert previous_state['observation'] == row['before_sha256']
        assert all(mask[a] for mask,a in zip(row['masks'],row['actions']))
        row.update(timing_opportunity=peek['opportunity'],timing_choice_eligible=peek['choice_eligible'],
                   timing_offer=pair,timing_features=peek['features'],timing_deferred=bool(deferred),
                   timing_recheck=recheck,timing_rule_actions=row['base_actions'],
                   timing_state_before=previous_state,timing_state_after=self._audit)
        return row, token
