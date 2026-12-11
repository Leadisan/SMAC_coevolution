"""Separately versioned event adapter; original shot-commit execution unchanged."""
from __future__ import annotations
from skill_evolution.timing_study import runtime as old
from skill_evolution.round3 import executors as ex

ORIGINAL_PROPOSE = ex.propose
MODES = ('legacy', 'broad', 'alternative')


def alternative_proposal(state, baseline, kwargs):
    """First attacking actor with a different legal target, ranked by current HP.

    This is a new event/binding package, not an unchanged strategic skill:
    highest currently visible effective HP, then distance and numeric id.
    No future trajectory, damage reservation or outcome is used in this ranking.
    """
    for actor in sorted(baseline['attack_assignments'], key=ex._order):
        unit = state['allies'].get(actor, {})
        if not unit.get('alive') or not ex._finite(unit.get('weapon_cooldown_loops')):
            continue
        targets = [target for target in state['visible_enemies']
                   if ex._native_legal(state, actor, target)
                   and baseline['actions'][ex._order(actor)] != 6 + int(target[1:])]
        if not targets:
            continue
        target = min(targets, key=lambda t: (
            -ex.FOCUS.effective_health(state['visible_enemies'][t]),
            state['relations'][actor][t]['distance'], int(t[1:])))
        return ORIGINAL_PROPOSE('shot_commit', state, baseline, kwargs,
                                old.launch_plan(state, actor, target))
    return {'eligible': False, 'done': True, 'plan': None}


def broad_proposal(state, baseline, kwargs):
    """First BASE-retreat actor with a physical legal attack alternative.

    Same actor order and residual-target allocator as original shot_commit;
    remove only the HP>=.30 and 1<cooldown_windows<=3 strategic entry gates.
    Alive, finite cooldown, legal/in-range target and actual alternative remain.
    """
    for actor in sorted(baseline['retreat_units'], key=ex._order):
        unit = state['allies'].get(actor, {})
        if not unit.get('alive') or not ex._finite(unit.get('weapon_cooldown_loops')):
            continue
        target, _ = ex._residual_target(state, baseline, kwargs, actor)
        if target is None or baseline['actions'][ex._order(actor)] == 6 + int(target[1:]):
            continue
        return ORIGINAL_PROPOSE('shot_commit', state, baseline, kwargs,
                                old.launch_plan(state, actor, target))
    return {'eligible': False, 'done': True, 'plan': None}


class Manager(old.Manager):
    def __init__(self, *, anchor_mode, **kwargs):
        if anchor_mode not in MODES:
            raise ValueError(anchor_mode)
        self.anchor_mode = anchor_mode
        super().__init__(**kwargs)

    def step(self, payload, n_agents):
        if ex.propose is not ORIGINAL_PROPOSE:
            raise RuntimeError('Concurrent or nested proposal interception')
        mode = self.anchor_mode
        scope = old.FEATURE_SCOPE
        def intercepted(cid, state, baseline, kwargs, plan=None):
            if mode == 'broad' and cid == 'shot_commit' and plan is None:
                return broad_proposal(state, baseline, kwargs)
            if mode == 'alternative' and cid == 'shot_commit' and plan is None:
                return alternative_proposal(state, baseline, kwargs)
            return ORIGINAL_PROPOSE(cid, state, baseline, kwargs, plan)
        ex.propose = intercepted
        old.FEATURE_SCOPE = ('Actor-local legal-menu trigger features; shared BASE/target binding; '
                             + mode + ' event definition, frozen shot_commit execution.')
        try:
            actions, telemetry = super().step(payload, n_agents)
        finally:
            ex.propose = ORIGINAL_PROPOSE
            old.FEATURE_SCOPE = scope
        telemetry['h1_coverage'] = {'version': 1, 'anchor_mode': mode,
            'executor_changed': False, 'strategic_gates_removed': mode in ('broad', 'alternative'),
            'target_binding_changed': mode == 'alternative'}
        return actions, telemetry
