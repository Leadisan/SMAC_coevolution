import unittest
from copy import deepcopy
from unittest.mock import patch
import numpy as np
from . import study
from .stage1 import DIR, read, digest, require
from .paired import panel_for, DEV, TEST, PRETEST, verify
from .measure import opportunities, admission, Window
from .feedback import substitute
from .skill_tasks_v9 import autonomous_qd_task_v9
from .dispatch import eval_job
from .seal import tags_for, calls_for
from .report import cross_stats

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example=read(DIR/'preflight/real/clone.json')
        cls.parent=read(DIR/'preflight/real/parent.json')
        cls.task=autonomous_qd_task_v9(3,cls.example,study.SLOTS)

    def test_no_evidence_of_skill_from_clone(self):
        a=admission(self.example,self.parent,'sk_test_clone')
        self.assertFalse(a['admitted'])
        self.assertEqual(a['changed'],0)
        self.assertEqual(a['eligible'],48)

    def test_separated(self):
        ids=set()
        for p in (*DEV,*TEST,PRETEST):
            panel=panel_for(p)
            for c in panel['cases']:
                self.assertNotIn(c['case_id'],ids)
                ids.add(c['case_id'])
        with self.assertRaises(ValueError):
            eval_job('bad',TEST[0],{}, {})
        with self.assertRaises(ValueError):
            eval_job('bad',DEV[0],{}, {},test=True)

    def test_wrong_outcomes_or_initial_state_must_abort(self):
        b=deepcopy(self.example)
        b['episodes'][0]['initial_state_hash']='c'*64
        with self.assertRaises(ValueError):
            admission(b,self.parent,'sk_test_clone')
        b=deepcopy(self.example)
        b['wins']+=1
        with self.assertRaises(ValueError):
            verify(b,panel_for('p0_audit_48'),[*study.SLOTS,'sk_test_clone'],'dev_eval')

    def test_trigger_sampling_and_no_unscaled_feedback(self):
        t=deepcopy(self.task)
        t['trigger_hints']['min_live_spread']=35.
        self.assertEqual(opportunities(t,self.example)['sampled_episodes_with_primary'],0)
        ctx=study.evidence(study.BASE,self.example,{}, {},study.META,[])
        self.assertNotIn('ret12p',str(ctx))
        self.assertNotIn('ep_return',str(ctx))
        self.assertNotIn('reset_config',str(ctx))
        self.assertNotIn('initial_state_hash',str(ctx))

    def test_exact_same_controls(self):
        q=study.insert_trial_rule_into_program_v9(study.BASE,'new_1',self.task)
        r=substitute(q,{'new_1':'sk_focus_fire'})
        expected=deepcopy(q)
        for item in expected['tactical_rules'][0]['assignments']:
            item['skill_id']='sk_focus_fire'
        self.assertEqual(r,expected)
        self.assertEqual(q['tactical_rules'][0]['when'],r['tactical_rules'][0]['when'])
        self.assertEqual(q['tactical_rules'][1:],r['tactical_rules'][1:])
        self.assertEqual(q['tactical_rules'][0]['assignments'][0]['skill_id'],'new_1')
        self.assertEqual(r['tactical_rules'][0]['assignments'][0]['skill_id'],'sk_focus_fire')

    def test_equal_charge_and_call_count(self):
        for a in study.ARMS:
            self.assertEqual(len(tags_for(2100,a)),39)
            self.assertEqual(len(calls_for(2100,a)),6)
        self.assertEqual(len({k for a in (*study.ARMS,'planning') for k in calls_for(2100,a)}),20)
        self.assertEqual(sum(study.ROUND_EXPLORE_STEPS)+sum(study.ROUND_HANDOVER_STEPS),550000)

    def test_crossed_test_ties_and_flips(self):
        self.assertEqual(cross_stats(np.zeros((3,5)))['conditional_sign_flip_p'],1.)
        self.assertEqual(cross_stats(np.ones((3,5)))['conditional_sign_flip_p'],.0625)

    def test_orchestration_without_touching_run(self):
        ev=deepcopy(self.example)
        ev['episodes']=ev['episodes'][:3]
        ev['outcomes']=ev['outcomes'][:3]
        ev['n']=3
        ev['wins']=sum(ev['outcomes'])
        for e in ev['episodes']:
            e['planner_telemetry'].pop('eligibility',None)
        seen={}
        def dummy_batch(jobs):
            for job in jobs.values():
                self.assertEqual(seen.setdefault(job['tag'],digest(job)),digest(job))
            return {k:ev for k in jobs}
        def dummy_train(seed,arm,r,model,meta,program):
            return dict(model,slots={k:v['slot'] for k,v in meta.items()}),{}
        base=dict(ckpt=str(DIR/'preflight/real/clone.pt'),ckpt_sha='test',slots=study.SLOTS)
        ctx=study.evidence(study.BASE,ev,{}, {},study.META,[])
        with patch.object(study,'batch',side_effect=dummy_batch),patch.object(study,'train_round',side_effect=dummy_train),\
             patch.object(study,'exact'),patch.object(study,'admission',return_value={'admitted':True}),\
             patch.object(study,'opportunities',return_value={}),patch.object(study,'propose_auto',return_value=(self.task,{})),\
             patch.object(study.upper,'demand',return_value=self.task),patch.object(study.upper,'replan',return_value=[study.BASE]*3):
            for a in study.ARMS:
                plans=study.run_arm(2100,a,base,ev,ctx,[self.task]*3)
                self.assertEqual(plans[a]['program'],study.BASE)
                self.assertTrue(all(t in seen for t in tags_for(2100,a)))
            self.assertEqual(set(seen),{k for a in study.ARMS for k in tags_for(2100,a)})

if __name__=='__main__':
    unittest.main()
