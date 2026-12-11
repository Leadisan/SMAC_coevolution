"""Recorded-observation replay checks execution contracts, not win benefit."""
import copy
import json
from pathlib import Path
import unittest
from skill_evolution.round3 import runtime as r

FIXTURE=r.ROOT/'artifacts/skill_evolution/pilot_v2_20261108/development/base/events.jsonl'
PRESET={'max_steps':4,'combat_params':{
    'window_fire':True,'range_preserving_move':True,'target_scoring':True}}


def advance(manager,payload):
    if not manager.active: manager.select('adaptive_focus_fire',posture='balanced')
    actions,t=manager.step(payload,5)
    manager.commit_final_actions(actions)
    return actions,t


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episodes={}
        with FIXTURE.open() as stream:
            for line in stream:
                e=json.loads(line)
                if e['event']=='skill_observation': cls.episodes.setdefault(e['episode'],[]).append(e['payload'])
                if e['event']=='episode_completed' and len(cls.episodes)>=8: break

    def test_shadow_preserves_full_actions_memory_and_stats(self):
        for observations in self.episodes.values():
            plain=r.BASE(**PRESET); shadow=r.Manager(arm='base',**PRESET)
            for obs in observations:
                untouched=copy.deepcopy(obs)
                a,ta=advance(plain,obs); b,tb=advance(shadow,obs)
                self.assertEqual(a,b)
                self.assertEqual(vars(plain),vars(shadow.manager))
                router=tb.pop('round3_router')
                self.assertEqual(ta,tb)
                self.assertIsNone(router['window'])
                self.assertEqual(0,router['activation_count'])
                self.assertEqual(obs,untouched)

    def test_actual_locality_budget_gaps_and_cross_native_boundary(self):
        counts={cid:0 for cid in r.CANDIDATES}; cross_boundary=0; repeated=0
        for cid in r.CANDIDATES:
            for observations in self.episodes.values():
                manager=r.Manager(arm=cid,**PRESET)
                windows={}; previous_native=None
                for step,obs in enumerate(observations):
                    if not manager.active: manager.select('adaptive_focus_fire',posture='balanced')
                    baseline=copy.deepcopy(manager.manager)
                    expected,_=baseline.step(obs,5)
                    actions,t=advance(manager,obs)
                    router=t['round3_router']; w=router['window']
                    self.assertTrue(r.legal(obs,actions,5))
                    self.assertIs(r.MODULE.allocate_adaptive_focus_fire,r.ALLOCATOR)
                    if w:
                        windows.setdefault(w['activation_id'],[]).append((step,w))
                        self.assertEqual(expected,w['baseline_actions'])
                        self.assertEqual(actions,w['selected_actions'])
                        for i,(a,b) in enumerate(zip(expected,actions)):
                            if f'u{i}' not in w['controlled_units']: self.assertEqual(a,b)
                        self.assertEqual(manager.manager.target_assignments,t['attack_assignments'])
                        for actor,role in t['roles'].items():
                            self.assertEqual(manager.manager.unit_states[actor]['role'],role)
                        if previous_native is not None and t['skill_step']==1 and w['slot']>1:
                            cross_boundary+=1
                    else:
                        self.assertEqual(expected,actions)
                    previous_native=t['skill_step']
                self.assertLessEqual(len(windows),3)
                ordered=list(windows.values())
                for rows in ordered:
                    self.assertLessEqual(len(rows),4)
                    self.assertEqual([w['slot'] for _,w in rows],list(range(1,len(rows)+1)))
                    self.assertEqual([s for s,_ in rows],list(range(rows[0][0],rows[0][0]+len(rows))))
                    self.assertTrue(rows[0][1]['changed_units'])
                    self.assertTrue(all(w['controlled_units']==rows[0][1]['controlled_units'] for _,w in rows))
                for a,b in zip(ordered,ordered[1:]): self.assertGreaterEqual(b[0][0]-a[-1][0],3)
                counts[cid]+=len(windows); repeated+=len(windows)>1
        self.assertTrue(all(v>0 for v in counts.values()),counts)
        self.assertGreater(repeated,0)
        self.assertGreater(cross_boundary,0,'Must exercise external persistence across a native reselection')

    def test_reset_drops_window_memory(self):
        manager=r.Manager(arm='shot_commit',**PRESET)
        for obs in next(iter(self.episodes.values())): advance(manager,obs)
        manager.reset()
        self.assertEqual(manager.activation_count,0)
        self.assertEqual(manager.step_index,0)
        self.assertIsNone(manager.plan)
        self.assertEqual(manager.next_allowed,0)


if __name__=='__main__': unittest.main()
