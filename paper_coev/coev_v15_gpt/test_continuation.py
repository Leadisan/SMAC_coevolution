import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import upper
from .run_v15 import (
    STUDY_ROOT, ORIGINAL, read, load_panel_v15, default_k0_program_v15,
    autonomous_curriculum_task_v15, K0_NEURAL_SKILLS_V15, LedgerSchedulerV15,
    assert_paired, sha, torch
)
from .supervise import jobs, counts, inputs, SEEDS, seed_dir
from .report import uncertainty,contrast
from .diagnostic import compare


class TestContinuation(unittest.TestCase):
    def test_identity(self):
        inputs()
        for s in SEEDS:
            m=seed_dir(s)/"k0/k0_manifest.json"
            self.assertEqual(sha(m),sha(seed_dir(s,ORIGINAL)/"k0/k0_manifest.json"))
            a=read(m)
            self.assertEqual(sha(a["k0_ckpt"]),a["k0_sha"])
            self.assertEqual(counts(seed_dir(s,ORIGINAL)/"ledgers/build_k0"),dict(demo=20000,skill_train=160000))

    def test_ports(self):
        for blind in (True,False):
            ports={}
            for arm,s,gpu,port,*_ in jobs(blind):
                self.assertIn(gpu,range(4))
                for wid in range(port,port+10):
                    self.assertLess(wid,150)
                    if wid in ports:
                        self.assertEqual(ports[wid],("arm_planonly",s))
                        self.assertEqual(arm,"arm_explonly")
                    ports[wid]=(arm,s)

    def test_terminal_count_only(self):
        p=LedgerSchedulerV15(default_k0_program_v15(),{k:i for i,k in enumerate(K0_NEURAL_SKILLS_V15)},None,2,torch.device("cpu"))
        old=list(p.step_idx)
        p.on_terminal(1,None,None)
        self.assertEqual(p.terminals,1)
        self.assertEqual(old,p.step_idx)
        with self.assertRaises(ValueError):
            p.on_terminal(2,None,None)

    def test_repeated_openings(self):
        x=uncertainty([[1,-1,0,1]]*3,nboot=100)
        self.assertEqual(x["mean_pp"],25)
        self.assertEqual(x["seed_and_case_ci95"],x["fixed_seeds_case_ci95"])

    def test_replay(self):
        q=seed_dir(8100)/"batch_check/batch_dev_explore_120.json"
        if not q.exists():
            self.skipTest("needs K0 development evaluation")
        d=read(q)
        self.assertEqual(d["n"],120)
        self.assertEqual(d["panel_sha256"],load_panel_v15("dev_explore_120")["sha256"])
        self.assertEqual(contrast(d,d)["saved"],0)
        self.assertEqual(compare(d,d,"sk_focus_fire","none")["broken"],0)
        ref=seed_dir(8100)/"k0/k0_explore_120.json"
        if ref.exists():
            y=read(ref)
            assert_paired(d,y)
            self.assertEqual([e["planner_telemetry"] for e in d["episodes"]],[e["planner_telemetry"] for e in y["episodes"]])
        def local(name,prompt,schema,sdir,check):
            ans=read(STUDY_ROOT/"synthetic_preflight/calls/schema_task/accepted.json")["answer"]
            ans.update(target_cells=sorted({e["planner_telemetry"]["opening_cell"] for e in d["episodes"]}),
                       active_phase="any",partner_skill_id="none",target_group="all_ranged",partner_group="none",insert_priority=2)
            ans["trigger"].update(min_live_spread=0,max_live_spread=40,min_alive_allies=1,max_alive_allies=6,
                                pressured_mode="none",require_isolated_ally=False,require_sync_volley_ready=False,
                                require_enemy_splash_or_clump=False,require_low_hp_enemy=False)
            with self.assertRaisesRegex(ValueError,"Earlier rules block"):
                check(ans)
            ans.update(insert_priority=0)
            return ans
        with patch.object(upper,"ask",local):
            _,stats=upper.ask_llm_skill_task_v15("test","",K0_NEURAL_SKILLS_V15,d,{},None,current=default_k0_program_v15())
            self.assertEqual(stats["estimated_unblocked_episodes"],120)

if __name__=="__main__":
    unittest.main()
