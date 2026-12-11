"""Protect unknown/dead/proxy semantics against misleading acceptance claims."""
import copy
import unittest

from skill_evolution.behavior_acceptance.analysis import observed_attack, observed_move, behavior_summary, stationary_sequences, call_record


def state():
    return {'game_loop': 16,
            'allies': {'u0': {'alive':True, 'position':[1.,1.], 'health':50., 'shield':0.,
                              'weapon_cooldown_loops':8., 'orders':[]}},
            'visible_enemies': {'e0':{'health':30.,'shield':10.}},
            'relations': {'u0':{'e0':{'smac_attack_available':True,'in_weapon_range':True}}}}


class ObservationSemanticsTests(unittest.TestCase):
    def test_terminal_missing_next_is_unknown_not_failure_or_kill(self):
        before = state()
        attack = observed_attack(before, None, 'u0', 'e0')
        move = observed_move(before, None, 'u0', {'target':'e0','predicted_destination':[1.,2.]})
        for result in [attack, move]:
            self.assertEqual(result['observation_status'], 'unknown_missing_next_observation')
            self.assertEqual(result['target_state'], 'unknown')
        self.assertNotIn('cooldown_restart_proxy', attack)
        self.assertNotIn('near_stationary', move)

    def test_lost_visibility_never_becomes_damage_or_kill(self):
        before = state(); after = copy.deepcopy(before)
        after['game_loop'] += 8
        after['visible_enemies'] = {}
        after['allies']['u0']['weapon_cooldown_loops'] = 20
        result = observed_attack(before, after, 'u0', 'e0')
        self.assertTrue(result['cooldown_restart_proxy'])
        self.assertEqual(result['target_state'], 'unknown_not_visible')
        self.assertEqual(result['damage_attribution'], 'not_identified')
        self.assertNotIn('target_net_hp_change', result)

    def test_current_order_and_hp_change_do_not_imply_attribution(self):
        before = state(); after = copy.deepcopy(before)
        after['game_loop'] += 8
        after['allies']['u0']['weapon_cooldown_loops'] = 0
        after['allies']['u0']['orders'] = [{'kind':'attack','target_unit':'e0'}]
        after['visible_enemies']['e0']['health'] -= 10
        result = observed_attack(before, after, 'u0', 'e0')
        self.assertFalse(result['cooldown_restart_proxy'])
        self.assertEqual(result['observed_attack_order'], 'requested_target')
        self.assertEqual(result['target_net_hp_change'], -10)
        self.assertEqual(result['damage_attribution'], 'not_identified')

    def test_sideways_motion_not_counted_as_planned_progress(self):
        before = state(); after = copy.deepcopy(before)
        after['game_loop'] += 8
        after['allies']['u0']['position'] = [2.,1.]
        result = observed_move(before, after, 'u0', {'target':'e0','predicted_destination':[1.,2.]})
        self.assertEqual(result['displacement'], 1.)
        self.assertEqual(result['forward_projection'], 0.)
        self.assertFalse(result['near_stationary'])
        self.assertFalse(result['forward_progress'])

    def test_resolve_orders_by_stable_precommand_tag(self):
        before = state(); before['visible_enemies']['e0']['tag'] = '1234'
        after = copy.deepcopy(before); after['game_loop'] += 8
        after['visible_enemies'] = {}
        after['allies']['u0']['orders'] = [{'kind':'attack','target_unit':None,'target_tag':'1234'}]
        result = observed_attack(before, after, 'u0', 'e0')
        self.assertEqual(result['observed_attack_order'], 'requested_target')
        self.assertEqual(result['target_state'], 'unknown_not_visible')
        after['allies']['u0']['orders'] = [{'kind':'attack','target_unit':None,'target_tag':None}]
        result = observed_attack(before, after, 'u0', 'e0')
        self.assertEqual(result['observed_attack_order'], 'unknown_unresolved_target')

    def test_stationary_sequences_require_adjacent_same_actor_action(self):
        rows = [dict(episode=1,actor='u0',step=step,action=action,activation_id=1,
                     observed={'near_stationary':True}) for step,action in [(0,2),(1,2),(3,2),(4,3)]]
        rows.append(dict(episode=2,actor='u0',step=0,action=2,activation_id=1,observed={'near_stationary':True}))
        chains = stationary_sequences(rows)
        self.assertEqual(len(chains),1)
        self.assertEqual((chains[0]['start_step'],chains[0]['end_step'],chains[0]['unit_steps']),(0,1,2))

    def test_post_action_proxy_does_not_rewrite_online_budget_exit(self):
        entries = [(3,{'controlled_units':['u0']})]
        observed = [{'actor':'u0','observed':{'cooldown_restart_proxy':True}}]
        record = call_record(1,1,entries,{'reason':'round3_slot_cap'},observed)
        self.assertEqual(record['end_reason'],'round3_slot_cap')
        self.assertTrue(record['observed_cooldown_restart_proxy'])
        unknown = [{'actor':'u0','observed':{'observation_status':'unknown_missing_next_observation'}}]
        record = call_record(1,1,entries,None,unknown)
        self.assertEqual(record['end_reason'],'episode_terminal_without_end_marker')
        self.assertEqual(record['behavior_rows'],1)
        self.assertEqual(record['last_action_observation_by_actor']['u0']['observation_status'],
                         'unknown_missing_next_observation')

    def test_dead_and_unknown_kept_out_of_measurable_denominator(self):
        before = state(); after = copy.deepcopy(before)
        after['game_loop'] += 8
        after['allies']['u0']['alive'] = False
        facts = {'target':'e0','predicted_destination':[1.,2.]}
        rows = [{'observed':observed_move(before,next_state,'u0',facts)} for next_state in [None,after,before]]
        summary = behavior_summary(rows, 'cooldown_kite')
        self.assertEqual(summary['unit_steps'],3)
        self.assertEqual(summary['measurable_unit_steps'],1)
        self.assertEqual(summary['near_stationary_steps'],1)
        self.assertEqual(summary['next_observation_states']['actor_dead'],1)
        self.assertEqual(summary['next_observation_states']['unknown_missing_next_observation'],1)


if __name__ == '__main__':
    unittest.main()
