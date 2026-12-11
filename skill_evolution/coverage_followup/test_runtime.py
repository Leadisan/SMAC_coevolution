import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from skill_evolution.coverage_followup import runtime as r
from skill_evolution.coverage_followup.preflight import advance,PRESET

FIXTURE=r.old.ROOT/'artifacts/research_sequence_v1_20261109/h1/development/skip/events.jsonl'

class CoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episodes={}
        with FIXTURE.open() as stream:
            for line in stream:
                e=json.loads(line)
                if e.get('episode',0)>4:break
                if e['event']=='skill_observation':cls.episodes.setdefault(e['episode'],[]).append(e['payload'])

    def test_skip_equals_base_and_legacy_matches_original(self):
        for obs in self.episodes.values():
            base=r.old.BASE(**PRESET);old=r.old.Manager(arm='skip',**PRESET)
            managers={mode:r.Manager(anchor_mode=mode,arm='skip',**PRESET) for mode in ('legacy','alternative')}
            for payload in obs:
                before=copy.deepcopy(payload);expected,_=advance(base,payload);a,ot=advance(old,payload)
                self.assertEqual(expected,a)
                for mode,m in managers.items():
                    actual,t=advance(m,payload);self.assertEqual(actual,expected)
                    self.assertEqual(vars(base),vars(m.manager))
                    if mode=='legacy' and t['h1_timing']['anchor_now']:
                        for key in ('actor','target','step','features'):
                            self.assertEqual(t['h1_timing']['anchor'][key],ot['h1_timing']['anchor'][key])
                self.assertEqual(payload,before)
                self.assertIs(r.ex.propose,r.ORIGINAL_PROPOSE)

    def test_new_target_is_current_legal_alternative_with_fixed_ranking(self):
        found=0
        for obs in self.episodes.values():
            m=r.Manager(anchor_mode='alternative',arm='skip',**PRESET)
            for payload in obs:
                _,t=advance(m,payload);trace=t['h1_timing']
                if not trace['anchor_now']:continue
                found+=1;state=payload['state'];a=trace['anchor']['actor'];target=trace['anchor']['target'];base=trace['baseline_actions']
                self.assertGreaterEqual(base[int(a[1:])],6)
                legal=[e for e in state['visible_enemies'] if r.ex._native_legal(state,a,e) and 6+int(e[1:])!=base[int(a[1:])]]
                best=min(legal,key=lambda e:(-r.ex.FOCUS.effective_health(state['visible_enemies'][e]),state['relations'][a][e]['distance'],int(e[1:])))
                self.assertEqual(target,best)
        self.assertGreater(found,0)

    def test_branch_prefix_budget_binding_and_actual_executor(self):
        for obs in self.episodes.values():
            records={}
            for arm in ('skip','now','d2','d4'):
                m=r.Manager(anchor_mode='alternative',arm=arm,**PRESET);rows=[]
                for payload in obs:
                    actions,t=advance(m,payload);trace=t['h1_timing'];rows.append(trace)
                    self.assertTrue(r.old.previous.legal(payload,actions,5))
                    if trace['window']:
                        anchor=trace['anchor'];actor=anchor['actor'];self.assertEqual(actions[int(actor[1:])],6+int(anchor['target'][1:]))
                        for i,(a,b) in enumerate(zip(actions,trace['baseline_actions'])):
                            if f'u{i}'!=actor:self.assertEqual(a,b)
                records[arm]=rows;windows=[x for x in rows if x['window']]
                self.assertLessEqual(len(windows),4)
                if windows:self.assertEqual(windows[0]['step'],windows[0]['anchor']['step']+r.old.DELAYS[arm])
            for arm,rows in records.items():
                for i,t in enumerate(rows):
                    self.assertEqual(t['anchor'],records['skip'][i]['anchor'])
                    if t['anchor'] and arm!='skip' and i<t['anchor']['step']+r.old.DELAYS[arm]:
                        self.assertEqual(t['selected_actions'],records['skip'][i]['selected_actions'])

    def test_exception_restores_global_hooks(self):
        m=r.Manager(anchor_mode='alternative',arm='now',**PRESET);scope=r.old.FEATURE_SCOPE
        with patch.object(r,'alternative_proposal',side_effect=RuntimeError('injected')):
            with self.assertRaises(RuntimeError):advance(m,next(iter(self.episodes.values()))[0])
        self.assertIs(r.ex.propose,r.ORIGINAL_PROPOSE)
        self.assertIs(r.old.MODULE.allocate_adaptive_focus_fire,r.old.ALLOCATOR)
        self.assertEqual(r.old.FEATURE_SCOPE,scope)

if __name__=='__main__':unittest.main()
