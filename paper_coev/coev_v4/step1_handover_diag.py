"""Step 1: Freeze brand-new unseen confirmation panels (confirm_test_300 + OOD) and run Handover GRU consistency diagnostic."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from paper_coev.config import ROOT, configure_runtime

configure_runtime()

from paper_coev.coev_options.models import load_any_model
from paper_coev.coev_options.options import OptionChainRunner, OptionSubprocVecEnv
from paper_coev.protocol import assert_paired, paired_stats, save_json, validate_panel
from paper_coev.vec_env import extract_public_step_info, generate_frozen_panel, load_frozen_panel


class ExactTrainSemanticsRunner(OptionChainRunner):
    """Matches training semantics: zeroes combat GRU & last_act at regroup handover."""

    @torch.no_grad()
    def act(self, obs_batch, avail_batch, env_indices, deterministic=True):
        k = len(env_indices)
        idx = torch.as_tensor(list(env_indices), dtype=torch.long, device=self.device)
        for b_i, w in enumerate(env_indices):
            if self.step_count[w] > 0 and self.active_regroup_id[w] is not None and self.regroup_tasks[w] is not None:
                _r, done, rec = self.regroup_tasks[w].advance(obs_batch[b_i], native_done=False)
                rcfg = self.planner_spec.get("regroup_policy", {})
                if (not done) and rcfg.get("early_contact_handover", False):
                    s_info = extract_public_step_info(obs_batch[b_i], avail_batch[b_i], self.race)
                    if rec["max_distance"] <= 5.0 and s_info["shootable_ally_frac"] >= 0.4:
                        done = True
                        rec["reason"] = "early_contact_handover"
                if done:
                    self.regroup_done_reason[w] = rec["reason"]
                    self.active_regroup_id[w] = None
                    self.regroup_tasks[w] = None
                    for h in self.h_combat.values():
                        h[:, w, :, :] = 0.0
                    self.last_act[w, :, :] = 0.0

        chosen_np = np.zeros((k, self.n_agents), dtype=np.int64)
        for b_i, w in enumerate(env_indices):
            rg_id = self.active_regroup_id[w]
            if rg_id is not None and self.regroup_tasks[w] is not None:
                go = torch.as_tensor(self.regroup_tasks[w].observe(obs_batch[b_i]), dtype=torch.float32, device=self.device)
                av = torch.as_tensor(avail_batch[b_i], dtype=torch.float32, device=self.device)
                acts, _, _, h_r_next, _ = self.regroup_skills[rg_id].act_step(
                    go, av, self.last_act[w], self.agent_ids[w], self.h_regroup[rg_id][:, w], deterministic=deterministic
                )
                self.h_regroup[rg_id][:, w] = h_r_next
                chosen_np[b_i] = acts.cpu().numpy()
                self.regroup_steps[w] += 1
            else:
                csid = self.cur_combat_skill[w]
                av = torch.as_tensor(avail_batch[b_i], dtype=torch.float32, device=self.device)
                ob = torch.as_tensor(obs_batch[b_i], dtype=torch.float32, device=self.device)
                acts, _, _, h_c_next, _ = self.combat_skills[csid].act_step(
                    ob, av, self.last_act[w], self.agent_ids[w], self.h_combat[csid][:, w], deterministic=deterministic
                )
                self.h_combat[csid][:, w] = h_c_next
                chosen_np[b_i] = acts.cpu().numpy()
            self.step_count[w] += 1
        chosen_t = torch.as_tensor(chosen_np, dtype=torch.long, device=self.device)
        self.last_act[idx] = F.one_hot(chosen_t, num_classes=self.n_actions).float()
        return chosen_np


def main() -> None:
    v4_dir = ROOT / "paper_coev/runs/bicoskill_v4_s101"
    pdir = v4_dir / "panels"
    pdir.mkdir(parents=True, exist_ok=True)

    l15_ids = set()
    for p in (ROOT / "paper_coev/runs/v2_protoss_400k_s101/panels").glob("*.json"):
        if p.name == "manifest.json":
            continue
        for c in load_frozen_panel(p)["cases"]:
            l15_ids.add(c["case_id"])

    specs = [
        ("confirm_test_300", "in_dist", 300, 900_000, 5, "main", "confirm_test"),
        ("confirm_ood_spawn_150", "ood_spawn_surrounded", 150, 920_000, 5, "generalization", "confirm_ood_spawn"),
        ("confirm_ood_roster_150", "ood_roster", 150, 940_000, 5, "generalization", "confirm_ood_roster"),
        ("confirm_ood_scale_6v6_150", "in_dist", 150, 960_000, 6, "generalization", "confirm_ood_scale_6v6"),
    ]
    for name, reg, n, sd, nu, st, su in specs:
        pnl = generate_frozen_panel(pdir / f"{name}.json", "protoss", reg, n, sd, nu, overwrite=False, study=st, suite=su)
        validate_panel(pnl)
        overlap = sum(1 for c in pnl["cases"] if c["case_id"] in l15_ids)
        assert overlap == 0, f"Overlap with L-15 in {name}: {overlap}"
        sha_short = pnl["sha256"][:12]
        print(f"[FROZEN PANEL] {name}: n={n}, sha={sha_short}, overlap_with_L15={overlap}", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v3_dir = ROOT / "paper_coev/runs/bicoskill_v3_main_s101"
    m_rg, _ = load_any_model(v3_dir / "skills/round1_regroup/regroup_balanced/model_final.pt", dev)
    m_cb, _ = load_any_model(v3_dir / "skills/round2_combat_kite_preserve/model_final.pt", dev)
    p_g = json.loads((v3_dir / "cards/planner_P_final_grounded_v2.json").read_text())
    dev_panel = load_frozen_panel(ROOT / "paper_coev/runs/v2_protoss_400k_s101/panels/dev_200.json")
    base_shadow = json.loads((v3_dir / "evals/dev_200__bicoskill_full_v2.json").read_text())

    diag_dir = v4_dir / "handover_diag"
    diag_dir.mkdir(parents=True, exist_ok=True)
    vec = OptionSubprocVecEnv(n_envs=20, race="protoss", regime="in_dist", n_units=5, base_seed=40400)
    try:
        rA = ExactTrainSemanticsRunner({"regroup_balanced": m_rg}, {"combat_kite_preserve": m_cb}, p_g, "protoss", 20, dev)
        evA = vec.evaluate_panel(dev_panel, rA, deterministic=True, strict_restart=True)
        save_json(diag_dir / "dev_200__reset_gru_early_true.json", evA)
        assert_paired(base_shadow, evA)
        psA = paired_stats(base_shadow, evA)
        print(f"ARM A (Reset GRU + early=True): {evA['wins']}/{evA['n']} ({evA['win_rate']*100:.1f}%) vs Shadow: {psA}", flush=True)

        p_no_early = json.loads(json.dumps(p_g))
        p_no_early["regroup_policy"]["early_contact_handover"] = False
        rB = ExactTrainSemanticsRunner({"regroup_balanced": m_rg}, {"combat_kite_preserve": m_cb}, p_no_early, "protoss", 20, dev)
        evB = vec.evaluate_panel(dev_panel, rB, deterministic=True, strict_restart=True)
        save_json(diag_dir / "dev_200__reset_gru_early_false.json", evB)
        assert_paired(base_shadow, evB)
        psB = paired_stats(base_shadow, evB)
        print(f"ARM B (Reset GRU + early=False): {evB['wins']}/{evB['n']} ({evB['win_rate']*100:.1f}%) vs Shadow: {psB}", flush=True)
        save_json(diag_dir / "summary.json", dict(
            base_shadow_wr=base_shadow["win_rate"],
            armA_reset_early_true=dict(wins=evA["wins"], wr=evA["win_rate"], vs_shadow=psA),
            armB_reset_early_false=dict(wins=evB["wins"], wr=evB["win_rate"], vs_shadow=psB),
        ))
    finally:
        vec.close()


if __name__ == "__main__":
    main()
