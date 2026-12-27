"""Offline guard tests using unmodified V5.3 trajectories as fixtures."""
import unittest
import json
from copy import deepcopy
from unittest.mock import patch
from . import study as s
from . import evaluate as ev
from .audit import check_plan, validate
from paper_coev.coev_v53 import study_v53 as v


class RecheckTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lock=v.read(v.DIR/"test_lock.json")
        cls.panel=v.read(v.DIR/"panels/blind_300.json")
        cls.full=v.read(v.DIR/"blind/blind_300/guided_r7_route.json")
        cls.latest=v.read(v.DIR/"blind/blind_300/guided_r7_global_best.json")

    def test_disjoint(self):
        hist=v.Exclusions.historical(s.DIR)
        self.assertEqual(hist.files,v.read(s.DIR/"protocol.json")["history"])
        for c in s.prepare()["cases"]:
            hist.add(c)

    def test_partial_reuse_reconstructs_all_300(self):
        cache={}
        for i,e in enumerate(self.full["episodes"]):
            cache[i,e["planner_telemetry"]["selected_sha256"]] = e,"full"
        plan = self.lock["plans"]["guided_r7_latest"]
        subset = ev.missing(self.panel,plan,self.full,cache)
        self.assertEqual(len(subset),81)
        self.assertEqual(len(ev.subset(self.panel,subset)["cases"]),81)
        for i in subset:
            e=self.latest["episodes"][i]
            cache[i,e["planner_telemetry"]["selected_sha256"]] = e,"extra"
        with patch.object(ev,"LOCK",v.DIR/"test_lock.json"):
            reconstructed=ev.combine(self.panel,plan,self.full,cache)
        self.assertEqual(reconstructed["sources"],{"full":219,"extra":81})
        self.assertEqual(reconstructed["outcomes"],self.latest["outcomes"])
        traces=lambda d:[e["planner_telemetry"]["actions_sha256"] for e in d["episodes"]]
        self.assertEqual(traces(reconstructed),traces(self.latest))
        self.assertEqual(reconstructed,json.loads(json.dumps(reconstructed)))

    def test_reject_misrouting_and_misalignment(self):
        plan=self.lock["plans"]["guided_r7_route"]
        d=deepcopy(self.full)
        d["episodes"][0]["planner_telemetry"]["selected_sha256"]="0"*64
        with self.assertRaises(ValueError):
            check_plan(d,plan,{})
        d=deepcopy(self.full)
        d["episodes"][0]["initial_state_hash"]="0"*64
        with self.assertRaises(ValueError):
            validate(d,self.panel,self.latest)

    def test_focus_bounds_and_general_workers(self):
        # The environment should not filter or resample natural workers.
        focus = v.TreeGuidedCombatEnv.__new__(v.TreeGuidedCombatEnv)
        focus.choice={"focused_workers":4,"domain":"spread_balanced"}
        focus.n_sampled=focus.n_in_domain=0
        focus.factories=[v.SMACv2EpisodeFactory("protoss","in_dist",5,50101+i) for i in range(16)]
        control=[v.SMACv2EpisodeFactory("protoss","in_dist",5,50101+i) for i in range(16)]
        for _ in range(20):
            for i in range(16):
                sp=focus._next_spec(i)
                if i<4:
                    self.assertTrue(v.spec_matches_domain(sp,"spread_balanced"))
                else:
                    self.assertEqual(v.digest(sp),v.digest(control[i].next_spec()))
        self.assertEqual(focus.n_sampled,320)
        self.assertLess(focus.n_in_domain,320)

    def test_training_budget(self):
        self.assertEqual(s.PROTOCOL["shared_steps"],v.SHARED_C1_STEPS+4*v.ROUND_STEPS)
        self.assertEqual(s.PROTOCOL["total_steps"],s.PROTOCOL["shared_steps"]+2*v.ROUND_STEPS)


if __name__=="__main__":
    unittest.main()
