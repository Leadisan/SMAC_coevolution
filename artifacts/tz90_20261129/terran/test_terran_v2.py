"""CPU-only Terran hard guards, healing scope, registry and interleaving checks."""
from pathlib import Path
import ctypes as ct
import sys
import unittest

ROOT=Path('/home/ubuntu/yunpan/RSI-STAR')
for p in (ROOT,ROOT/'SMAC_skills/skills',ROOT/'artifacts/protoss95_glm_20261125'):
    if str(p) not in sys.path:sys.path.insert(0,str(p))
from rl_v3.fm_runtime import ForwardModel,pack,legal_mask,validate_actions
from rl_v3.g6_fixtures import state
from artifacts.tz90_20261129.policies import make_policy
import numpy as np


def guard(s,base,i,a):
    fm=ForwardModel('terran');f=fm.lib.guard_terran_v2
    f.argtypes=[ct.POINTER(ct.c_double),ct.POINTER(ct.c_int),ct.POINTER(ct.c_int),ct.c_int,ct.c_int]
    raw=pack(s,'terran');mask=legal_mask(s).astype(np.int32);base=np.array(base,np.int32)
    return f(fm.pointer(raw),fm.pointer(mask),fm.pointer(base),i,a)


class TerranTests(unittest.TestCase):
    def test_ready_shot_guard_escape_exception_and_healing_veto(self):
        s=state('terran',own=[(48,8,8)],foes=[(48,13.5,8)])
        base=[1,0,0,0,0]
        self.assertEqual(guard(s,base,0,5),0)
        s['allies']['u0']['health']=10.
        self.assertEqual(guard(s,base,0,5),1)
        self.assertEqual(guard(s,base,0,4),0)
        s=state('terran',own=[(48,8,8,10),(54,7,8)],foes=[(48,13.5,8)])
        self.assertEqual(guard(s,[1,6,0,0,0],0,5),0)
        s=state('terran',own=[(51,8,8,125,5)],foes=[(48,13,8)])
        self.assertEqual(guard(s,[6,0,0,0,0],0,5),0)

    def test_medical_guard_only_more_urgent_legal_patient(self):
        s=state('terran',own=[(54,8,8),(48,9,8,25),(48,9,9,10)],foes=[])
        base=[7,1,1,0,0]
        self.assertEqual(guard(s,base,0,1),0);self.assertEqual(guard(s,base,0,4),0)
        self.assertEqual(guard(s,base,0,8),1)
        self.assertEqual(guard(s,[8,1,1,0,0],0,7),0)

    def test_medfix_scopes_preserve_single_medic_and_nonconflicts(self):
        s=state('terran',own=[(54,8,8),(54,8,9),(48,9,8,20),(48,9,9,10)],foes=[])
        p=make_policy('terran','t_v2:medfix=conflict_only,fm=off')
        p.inner.is_spread=False
        self.assertEqual(p.medfix(s,[8,8,1,1,0]),[8,9,1,1,0])
        self.assertEqual(p.medfix(s,[8,9,1,1,0]),[8,9,1,1,0])
        s['allies']['u1']['alive']=False
        self.assertEqual(p.medfix(s,[8,0,1,1,0]),[8,0,1,1,0])
        p=make_policy('terran','t_v2:medfix=spread,fm=off');p.inner.is_spread=False
        self.assertEqual(p.medfix(s,[8,0,1,1,0]),[8,0,1,1,0])

    def test_all_off_exact_incumbent_and_new_episode_no_leak(self):
        def run():
            p=make_policy('terran','t_v2:medfix=off,spreadfix=off,fm=off')
            g=make_policy('terran','incumbent');out=[]
            for t in range(5):
                s=state('terran',own=[(51,8,8),(48,9,8),(54,8,9)],step=t)
                base=[6,6,1,0,0];a=p.act(s,base.copy())[0];expected=g.act(s,base.copy())[0]
                self.assertEqual(a,expected);validate_actions(a,legal_mask(s));out.append(a)
            return out
        a=run()
        fm=ForwardModel('terran',length=48,passes=1)
        fm.choose(state('terran'),[[1,1,0,0,0]])
        self.assertEqual(run(),a)

    def test_search_cannot_override_guards_with_arbitrary_prior(self):
        s=state('terran',own=[(48,8,8)],foes=[(48,13.5,8)])
        fm=ForwardModel('terran',length=8,passes=0,joint=0)
        a,info=fm.choose(s,[[1,0,0,0,0],[5,0,0,0,0]],[0,1e9])
        self.assertEqual(a,[1,0,0,0,0]);self.assertLess(info['seed_scores'][1],-1e90)


if __name__=='__main__':unittest.main(verbosity=2)
