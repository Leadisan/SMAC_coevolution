"""Public-only SC2 snapshots of P0 selection, action constraints and handovers."""
from copy import deepcopy
import math
import unittest

import numpy as np

from .contracts import ContractHistory, binding_features
from .p0_intercept import LIMIT, P0Intercept, charging, intercept_point


def unit(kind, x, y, cooldown=0):
    return dict(unit_type_id=kind, position=[x, y], alive=True, health=75., shield=40.,
                weapon_cooldown_loops=cooldown)


def world():
    state = dict(allies={'u0': unit(73, 11.2, 12), 'u1': unit(74, 14, 10, 20),
                         'u2': unit(74, 14.8, 11, 3), 'u3': {'alive':False}, 'u4': {'alive':False}},
                 visible_enemies={'e3':unit(73, 10, 10)})
    return refresh(state)


def refresh(state):
    """Public motion destinations and current SMAC command availability, centre-to-centre."""
    state['relations'], state['movement_candidates'] = {}, {}
    for a, actor in state['allies'].items():
        if not actor['alive']:
            continue
        x, y = actor['position']
        offset = ((0, 2), (0, -2), (2, 0), (-2, 0))
        state['movement_candidates'][a] = {str(i):{'destination':[x+dx,y+dy]}
                                           for i,(dx,dy) in enumerate(offset,2)}
        state['relations'][a] = {e:{'smac_attack_available': b['alive'] and
                                    math.dist([x,y], b['position']) <= LIMIT[actor['unit_type_id']]}
                                 for e,b in state['visible_enemies'].items()}
    return state


def legal(state):
    mask = np.zeros((5, 11), bool)
    for a, actor in state['allies'].items():
        i = int(a[1:])
        if actor['alive']:
            mask[i, 1] = True
            for m in state['movement_candidates'][a]:
                mask[i, int(m)] = True
            for e, relation in state['relations'][a].items():
                mask[i, 6+int(e[1:])] = relation['smac_attack_available']
        else:
            mask[i, 0] = True
    return mask


class P0Tests(unittest.TestCase):
    def setUp(self):
        self.controller = P0Intercept()
        self.state = world()
        previous = deepcopy(self.state)
        previous['visible_enemies']['e3']['position'] = [9.4, 10]
        self.h = ContractHistory(previous_state=refresh(previous), base_action=np.array([1,9,9,0,0]),
                                 previous_exec_action=np.array([2,9,9,0,0]))

    def bind(self):
        return self.controller.try_bind(12, self.state, self.h)

    def test_binding_is_public_and_deterministic(self):
        bound = self.bind()
        self.assertEqual((bound.units,bound.target_enemy,bound.protect_ally), ((0,2),'e3','u1'))
        roles, targets, protect = binding_features(bound)
        np.testing.assert_array_equal(roles, [1,3,2,0,0])
        np.testing.assert_array_equal(targets, [0,0,0,1,0])
        np.testing.assert_array_equal(protect, [0,1,0,0,0])
        # Private enemy orders, cooldown and undiscovered states must be irrelevant.
        self.state['enemies'] = object()
        for payload in (self.h.previous_state,self.state):
            payload['visible_enemies']['e3'].update(orders=object(), weapon_cooldown_loops=object())
        second = self.bind()
        self.assertEqual((second.units,second.target_enemy,second.protect_ally),
                         (bound.units,bound.target_enemy,bound.protect_ally))
        # Data order is reversed for a tie; lowest visible enemy slot wins.
        for state in (self.h.previous_state, self.state):
            state['visible_enemies']['e1'] = deepcopy(state['visible_enemies']['e3'])
            refresh(state)
        self.assertEqual(self.bind().target_enemy, 'e1')

    def test_e1_declines_conflicting_binding(self):
        self.state['allies']['u1']['weapon_cooldown_loops'] = 0
        self.assertIsNone(self.bind())
        self.assertEqual(self.controller.rejection, 'P0_B_equals_s_conflicts_with_E1')
        # An overlapping B/s candidate which was already physically ineligible is not counted.
        self.state['visible_enemies']['e3']['health'] = 10
        self.state['visible_enemies']['e3']['shield'] = 20
        self.assertIsNone(self.bind())
        self.assertIsNone(self.controller.rejection)

    def test_startup_line_charge_and_current_g_swing(self):
        self.state['allies']['u0']['position'] = [11.2,11.]
        self.assertIsNone(self.bind())
        self.state['allies']['u0']['position'] = [11.2,11.01]
        self.assertIsNotNone(self.bind())
        self.state['visible_enemies']['e0'] = unit(74,11.2,11.5)
        self.h.base_action[0] = 6
        self.assertIsNone(self.bind())
        self.h.base_action[0] = 1
        self.assertIsNotNone(self.bind())
        self.h.previous_state = None
        self.assertIsNone(self.bind())

    def test_masks_block_crossing_and_force_a_ready_support_shot(self):
        binding = self.bind()
        e = self.state['visible_enemies']['e3']
        a,s,b = [self.state['allies'][k] for k in ('u0','u1','u2')]
        a['position'] = [12.,8.2]
        s['position'] = [14.,14.]
        refresh(self.state)
        mask = self.controller.action_mask(12,self.state,binding,legal(self.state))
        point = intercept_point(e,s)
        self.assertLess(math.dist([10.88,8.2],point), math.dist(a['position'],point))
        self.assertFalse(mask[0,5])  # that west step improves distance but crosses past e (E4)
        self.assertTrue(mask[0,2])   # moving north keeps s's side
        self.assertEqual(np.flatnonzero(mask[1]).tolist(), [9])
        b['weapon_cooldown_loops'] = 5
        self.assertEqual(np.flatnonzero(self.controller.action_mask(12,self.state,binding,legal(self.state))[1]).tolist(),[1,9])
        a['position'] = list(point)
        refresh(self.state)
        mask = self.controller.action_mask(12,self.state,binding,legal(self.state))
        self.assertFalse(mask[0,2:6].any())
        self.assertTrue(mask[0,1])

    def test_x4_counts_only_real_contract_intervals(self):
        bound = self.bind()
        for step in range(12,15):
            if step > 12:
                self.h.previous_state = deepcopy(self.state)
                self.state['visible_enemies']['e3']['position'][0] += .4
                refresh(self.state)
            decision = self.controller.check_exit(step,self.state,bound)
            again = self.controller.check_exit(step,self.state,bound)
            self.assertEqual(decision, again)
            self.assertEqual(bound.memory['blocked'], step-12)
            if step < 14:
                self.assertIsNone(decision)
            else:
                self.assertEqual((decision.kind,decision.reason), ('hard','no_feasible_route'))

    def test_t1_uses_charge_definition_but_never_rebinds(self):
        bound = self.bind()
        self.h.previous_state = deepcopy(self.state)
        self.state['visible_enemies']['e3']['position'] = [10,10.6]
        self.state['allies']['u3'] = unit(74,10,15,25)
        refresh(self.state)
        self.assertFalse(charging(self.h.previous_state,self.state,'e3','u1'))
        self.assertTrue(charging(self.h.previous_state,self.state,'e3','u3'))
        self.assertIsNone(self.controller.check_exit(13,self.state,bound))
        self.assertEqual(bound.protect_ally,'u1')
        self.h.previous_state = deepcopy(self.state)
        self.h.previous_exec_action[0] = 1
        exit = self.controller.check_exit(14,self.state,bound)
        self.assertEqual((exit.kind,exit.reason),('soft','charge_stopped'))

    def test_t2_two_unsupported_beats(self):
        bound = self.bind()
        self.h.previous_exec_action[0] = 1
        self.state['allies']['u2']['position'] = [22,16]
        for step in (13,14):
            self.h.previous_state = deepcopy(self.state)
            self.state['visible_enemies']['e3']['position'][0] += .4
            refresh(self.state)
            decision = self.controller.check_exit(step,self.state,bound)
            if step == 13:
                self.assertIsNone(decision)
            else:
                self.assertEqual((decision.kind,decision.reason),('soft','support_unreachable'))

    def test_t3_suppresses_soft_and_learned_handover_until_hard_exit(self):
        bound = self.bind()
        self.state['allies']['u0']['position'] = [11,10]
        self.state['allies']['u1']['position'] = [12,10]
        refresh(self.state)
        self.h.previous_state = deepcopy(self.state)  # e stopped moving on engagement
        self.h.previous_exec_action[0] = 1
        self.assertIsNone(self.controller.check_exit(13,self.state,bound))
        self.assertFalse(bound.allow_termination)
        mask = self.controller.action_mask(13,self.state,bound,legal(self.state))
        for entry in mask:
            self.assertEqual(np.flatnonzero(entry).tolist(), [9])
        self.assertEqual(self.controller.check_exit(18,self.state,bound).reason,'max_steps')
        self.state['allies']['u2']['alive'] = False
        self.assertEqual(self.controller.check_exit(14,self.state,bound).reason,'support_dead')

    def test_x1_x2_x5_x6_public_causes(self):
        bound = self.bind()
        for role,reason in (('u0','interceptor_dead'),('u1','protected_dead'),('u2','support_dead')):
            state = deepcopy(self.state)
            state['allies'][role]['alive'] = False
            self.assertEqual(self.controller.check_exit(13,state,bound).reason,reason)
        state = deepcopy(self.state)
        state['visible_enemies']['e3']['alive'] = False
        self.assertEqual(self.controller.check_exit(13,state,bound).reason,'target_dead')
        del state['visible_enemies']['e3']
        self.assertEqual(self.controller.check_exit(13,state,bound).reason,'target_not_visible')
        state = deepcopy(self.state)
        state['allies']['u4'] = unit(4,30,30)
        self.assertEqual(self.controller.check_exit(13,state,bound).reason,'intercept_point_too_far')
        state['terminal'] = True
        self.assertEqual(self.controller.check_exit(13,state,bound).reason,'episode_end')


if __name__ == '__main__':
    unittest.main()
