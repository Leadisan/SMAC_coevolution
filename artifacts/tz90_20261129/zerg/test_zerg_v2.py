"""CPU-only Zerg native-stat kernel fixtures and hard constraints."""
from pathlib import Path
import ctypes as ct
import sys
import unittest
import numpy as np

ROOT=Path('/home/ubuntu/yunpan/RSI-STAR')
for p in (ROOT,ROOT/'SMAC_skills/skills',ROOT/'artifacts/protoss95_glm_20261125'):
    if str(p) not in sys.path:sys.path.insert(0,str(p))
from rl_v3.fm_runtime import ForwardModel,pack,legal_mask,validate_actions
from rl_v3.g6_fixtures import state
from artifacts.tz90_20261129.policies import make_policy


class ZergTests(unittest.TestCase):
    def test_regeneration_and_baneling_exact_blast_boundary(self):
        fm=ForwardModel('zerg',length=4,passes=0)
        raw=pack(state('zerg',own=[(107,8,8,50)],foes=[]),'zerg')
        self.assertAlmostEqual(fm.simulate(raw,[1,0,0,0,0])[0,2],50.068,places=10)
        fm=ForwardModel('zerg',length=1,passes=0)
        s=state('zerg',own=[(9,8,8)],foes=[(105,8.75,8),(107,10.825,8),(107,8,10.826)])
        raw=pack(s,'zerg');raw[5:,4]=100.
        out=fm.simulate(raw,[6,0,0,0,0])
        self.assertEqual(out[0,2],0.);self.assertEqual(out[5,2],0.)
        self.assertAlmostEqual(out[6,2],55.017,places=6)
        self.assertEqual(out[7,2],90.)

    def test_baneling_death_chain_and_double_elimination_penalty(self):
        fm=ForwardModel('zerg',length=1,passes=0)
        s=state('zerg',own=[(9,8,8,10)],foes=[(9,8.75,8,10),(105,9.5,8)])
        raw=pack(s,'zerg');out=fm.simulate(raw,[6,0,0,0,0])
        self.assertEqual(out[0,2],0.);self.assertEqual(out[5,2],0.);self.assertEqual(out[6,2],0.)
        a,info=fm.choose(s,[[6,0,0,0,0]])
        self.assertLessEqual(info['seed_scores'][0],0.)
        validate_actions(a,legal_mask(s))

    def test_hydra_stop_ring_guard_and_baneling_exception(self):
        fm=ForwardModel('zerg');guard=fm.lib.guard_zerg_v2
        guard.argtypes=[ct.POINTER(ct.c_double),ct.POINTER(ct.c_int),ct.POINTER(ct.c_int),ct.c_int,ct.c_int]
        def allowed(s):
            raw=pack(s,'zerg');m=legal_mask(s).astype(np.int32);base=np.array([1,0,0,0,0],np.int32)
            return guard(fm.pointer(raw),fm.pointer(m),fm.pointer(base),0,5)
        s=state('zerg',own=[(107,8,8,90,3)],foes=[(107,14,8)])
        self.assertEqual(allowed(s),0)
        s=state('zerg',own=[(107,8,8,90,3)],foes=[(107,14,8),(9,11,8)])
        self.assertEqual(allowed(s),1)

    def test_hybrid_open_bane_snipe_and_spread_slots(self):
        p=make_policy('zerg','z_v2:base=hybrid_open,fm=off')
        s=state('zerg',own=[(107,8,8),(107,8,9),(105,9,8)],foes=[(9,12,8),(107,12,9)])
        acts,_=p.act(s,None)
        self.assertEqual(acts[:2],[6,6]);validate_actions(acts,legal_mask(s))
        p=make_policy('zerg','z_v2:base=hybrid_open,fm=off')
        s=state('zerg',own=[(107,4,4),(107,24,24),(9,15,15)],foes=[])
        acts,_=p.act(s,None);self.assertIs(p.base,p.clean);validate_actions(acts,legal_mask(s))

    def test_off_incumbent_and_instance_reset_are_exact(self):
        from z_v1 import old_forecast
        p=make_policy('zerg','z_v2:base=incumbent,fm=off');g=old_forecast.Policy('forecast')
        for t in range(3):
            s=state('zerg',step=t)
            self.assertEqual(p.act(s,None)[0],g.act(s,None)[0])
        a=ForwardModel('zerg',length=8,passes=1);s=state('zerg');base=[1,1,0,0,0]
        before=a.choose(s,[base]);ForwardModel('zerg',length=64,passes=2).choose(s,[base])
        self.assertEqual(a.choose(s,[base]),before)


if __name__=='__main__':unittest.main(verbosity=2)
