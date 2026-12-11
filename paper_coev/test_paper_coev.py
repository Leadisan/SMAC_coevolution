"""Comprehensive CPU unit tests for BiCoSkill V2 (paper_coev) — ZERO SC2, ZERO GPU."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

from paper_coev.config import SMACV2_ROOT, TMP_ROOT, configure_runtime

configure_runtime()

from paper_coev import sc2_worker_proc
from paper_coev.distillation import distill
from paper_coev.entity_networks import EntityCTDEActorCritic
from paper_coev.networks import (
    HierarchicalSkillRunner,
    LLMOnlyPolicyRunner,
    RecurrentCTDEActorCritic,
    SinglePolicyRunner,
)
from paper_coev.ppo_trainer import RewardContractSandbox
from paper_coev.protocol import assert_paired, digest, validate_panel
from paper_coev.qd_archive import BehaviorGridArchive
from paper_coev.run_coev_stage import (
    build_fixed_multi_skill_contracts,
    init_stage_panels,
    validate_contracts_spec,
    verify_and_summarize_causal_eval,
)
from paper_coev.run_strict_ood import assert_ood_disjoint
from paper_coev.upper_planner import (
    export_llm_prompt_bundle,
    synthesize_exploration_contracts,
    synthesize_grounded_planner,
    synthesize_stale_planner,
    verify_planner_response,
)
from paper_coev.vec_env import (
    SMACv2EpisodeFactory,
    classify_opening_regime,
    exact_mcnemar,
    extract_public_step_info,
    get_obs_layout,
    load_frozen_panel,
    wilson_ci,
)


def test_stats() -> None:
    lo, hi = wilson_ci(80, 100)
    assert 0.70 < lo < 0.72 and 0.86 < hi < 0.88, f"Bad Wilson CI: {(lo, hi)}"
    mc = exact_mcnemar([0, 0, 0, 0, 1, 1], [1, 1, 1, 1, 1, 1])
    assert mc["saved"] == 4 and mc["lost"] == 0 and mc["net"] == 4
    assert abs(mc["p_value"] - 0.125) < 1e-6, f"Bad McNemar p: {mc['p_value']}"


def test_ood_and_pure_curriculum_factories() -> None:
    f_tr_r = SMACv2EpisodeFactory(race="protoss", regime="train_ood_roster", seed=1)
    f_oo_r = SMACv2EpisodeFactory(race="protoss", regime="ood_roster", seed=2)
    f_pr = SMACv2EpisodeFactory(race="protoss", regime="pure_with_rare", seed=5)
    for _ in range(100):
        assert f_tr_r.next_spec()["meta"]["rare_count"] <= 1
        assert f_oo_r.next_spec()["meta"]["rare_count"] >= 2
        assert f_pr.next_spec()["meta"]["rare_count"] >= 1

    f_tr_s = SMACv2EpisodeFactory(race="protoss", regime="pure_reflect", seed=3)
    f_oo_s = SMACv2EpisodeFactory(race="protoss", regime="pure_surrounded", seed=4)
    for _ in range(60):
        assert f_tr_s.next_spec()["meta"]["spawn_kind"] == "reflect"
        assert f_oo_s.next_spec()["meta"]["spawn_kind"] == "surrounded"


def test_obs_layout_and_public_parser() -> None:
    assert get_obs_layout("protoss", 5)["total"] == 92
    assert get_obs_layout("protoss", 6)["total"] == 110
    assert get_obs_layout("protoss", 8)["total"] == 146
    assert get_obs_layout("terran", 5)["total"] == 82
    assert get_obs_layout("zerg", 5)["total"] == 82

    obs = np.zeros((5, 92), dtype=np.float32)
    avail = np.ones((5, 11), dtype=np.float32)
    avail[:, 0] = 0.0
    lay = get_obs_layout("protoss", 5)
    own_s = lay["own_start"]
    for i in range(5):
        obs[i, own_s] = 1.0
        obs[i, own_s + 1] = 1.0
        obs[i, own_s + 2] = (16.0 + 0.3 * i) / 32.0
        obs[i, own_s + 3] = 16.0 / 32.0
        tid = 2 if i == 0 else (1 if i < 3 else 0)
        obs[i, own_s + 4 + tid] = 1.0
    info = extract_public_step_info(obs, avail, "protoss", actions=np.array([6, 6, 6, 7, 2]))
    reg = classify_opening_regime(info)
    assert info["alive_count"] == 5 and info["rare_alive"] == 1 and info["melee_alive"] == 2
    assert reg["spawn_layout"] == "compact" and reg["regime_4"] == "compact_with_rare"
    assert abs(info["focus_concentration"] - 0.75) < 1e-5

    llm = LLMOnlyPolicyRunner("protoss", n_agents=5)
    acts = llm.act(obs[None, ...], avail[None, ...], env_indices=[0])
    assert acts.shape == (1, 5)
    for i in range(5):
        assert avail[i, acts[0, i]] > 0.5


def test_reward_sandbox_security_and_caps() -> None:
    sb = RewardContractSandbox(
        "(0.05 * focus_concentration * in_contact) - (0.04 * multi_ally_drop)",
        step_cap=0.05,
        ep_cap=0.20,
        anneal_end_frac=0.75,
    )
    pub = dict(focus_concentration=1.0, in_contact=1.0, multi_ally_drop=0.0)
    used = 0.0
    total = 0.0
    for _ in range(20):
        r, used = sb.evaluate_step(pub, progress=0.0, ep_l1_used=used)
        assert abs(r) <= 0.05 + 1e-9
        total += abs(r)
    assert abs(total - 0.20) < 1e-6
    r_late, _ = sb.evaluate_step(pub, progress=0.80, ep_l1_used=0.0)
    assert r_late == 0.0

    for expr in (
        "__import__('os').system('echo pwn')",
        "env.get_state()",
        "hidden_enemy_pos + 1",
        "[x for x in range(10)]",
        "(lambda x: x)(1)",
    ):
        try:
            RewardContractSandbox(expr)
            raise AssertionError(f"Sandbox failed to reject: {expr}")
        except ValueError:
            pass


def test_shadow_gru_hierarchical_runner_and_2x2_fallback() -> None:
    device = torch.device("cpu")
    m0 = EntityCTDEActorCritic(92, 185, 11, 5, race="protoss", hidden_dim=32, entity_dim=24)
    m1 = EntityCTDEActorCritic(92, 185, 11, 5, race="protoss", hidden_dim=32, entity_dim=24)
    planner = dict(
        default_skill="S0_base",
        switch_cooldown=2,
        regime_rules=[dict(when={"spawn_layout": "compact"}, skill="S1_spec")],
        phase_rules=[],
    )
    obs = np.zeros((2, 5, 92), dtype=np.float32)
    avail = np.ones((2, 5, 11), dtype=np.float32)
    avail[:, :, 0] = 0.0
    lay = get_obs_layout("protoss", 5)
    own_s = lay["own_start"]
    for i in range(5):
        obs[0, i, own_s] = 1.0
        obs[0, i, own_s + 2] = 0.5
        obs[0, i, own_s + 3] = 0.5
        obs[1, i, own_s] = 1.0
        obs[1, i, own_s + 2] = 0.05 + 0.1 * i
        obs[1, i, own_s + 3] = 0.1 + 0.2 * i

    r_k1 = HierarchicalSkillRunner({"S0_base": m0, "S1_spec": m1}, planner, "protoss", n_envs=2, device=device)
    r_k1.reset_envs([0, 1], obs, avail)
    acts = r_k1.act(obs, avail, [0, 1], deterministic=True)
    assert acts.shape == (2, 5)
    assert r_k1.cur_skill[0] == "S1_spec" and r_k1.cur_skill[1] == "S0_base"
    assert float(r_k1.h["S0_base"][:, 0].abs().sum()) > 0.0
    assert float(r_k1.h["S1_spec"][:, 1].abs().sum()) > 0.0

    r_k0 = HierarchicalSkillRunner({"S0_base": m0}, planner, "protoss", n_envs=2, device=device)
    r_k0.reset_envs([0, 1], obs, avail)
    r_k0.act(obs, avail, [0, 1], deterministic=True)
    assert r_k0.cur_skill[0] == "S0_base" and r_k0.cur_skill[1] == "S0_base"


def test_entity_cross_scale_5v5_to_6v6_and_8v8_and_equivariance() -> None:
    torch.manual_seed(7)
    device = torch.device("cpu")
    model = EntityCTDEActorCritic(92, 130, 11, 5, race="protoss", hidden_dim=32, entity_dim=24)
    model.eval()

    # Save and reload via generic RecurrentCTDEActorCritic.load()
    ckpt_p = TMP_ROOT / "test_entity_v2.pt"
    model.save(ckpt_p, metadata={"test": True})
    loaded, meta = RecurrentCTDEActorCritic.load(ckpt_p, device)
    assert isinstance(loaded, EntityCTDEActorCritic) and meta["test"] is True

    # 1. Exact enemy-slot permutation equivariance on 5v5
    lay5 = get_obs_layout("protoss", 5)
    obs5 = torch.randn(1, 3, 92)
    en_s, al_s, ef = lay5["enemy_start"], lay5["ally_start"], lay5["enemy_feat"]
    perm = [3, 0, 4, 1, 2]
    obs5_p = obs5.clone()
    en = obs5[:, :, en_s:al_s].reshape(1, 3, 5, ef)
    obs5_p[:, :, en_s:al_s] = en[:, :, perm, :].reshape(1, 3, 5 * ef)
    la5 = torch.zeros(1, 3, 11)
    la5[:, :, 2] = 1.0
    aid5 = torch.eye(5)[:3].unsqueeze(0)
    h0 = torch.zeros(1, 3, 32)
    with torch.no_grad():
        logits, _ = loaded._encode_actor(loaded.build_actor_input(obs5, la5, aid5), h0)
        logits_p, _ = loaded._encode_actor(loaded.build_actor_input(obs5_p, la5, aid5), h0)
    assert torch.allclose(logits[:, :, :6], logits_p[:, :, :6], atol=1e-5), "Move logits not enemy-permutation invariant!"
    assert torch.allclose(logits[:, :, 6:][:, :, perm], logits_p[:, :, 6:], atol=1e-5), "Attack logits not enemy-permutation equivariant!"

    # 2. Zero-cheat: actor logits have 0.0 dependence on global state
    st_a = torch.randn(3, 130)
    st_b = torch.randn(3, 130) * 100.0
    avail5 = torch.ones(3, 11)
    avail5[:, 0] = 0.0
    a1, lp1, _, _, _ = loaded.act_step(obs5[0], avail5, la5[0], aid5[0], h0, state=st_a, h_critic=h0, deterministic=True)
    a2, lp2, _, _, _ = loaded.act_step(obs5[0], avail5, la5[0], aid5[0], h0, state=st_b, h_critic=h0, deterministic=True)
    assert torch.equal(a1, a2) and torch.allclose(lp1, lp2, atol=0.0)

    # 3. Zero-shot cross-scale 5v5 -> 6v6 and 8v8 on SinglePolicyRunner, HierarchicalSkillRunner, and LLMOnlyPolicyRunner
    for target_n in (6, 8):
        lay_n = get_obs_layout("protoss", target_n)
        obs_n = np.zeros((2, target_n, lay_n["total"]), dtype=np.float32)
        own_s = lay_n["own_start"]
        obs_n[:, :, own_s] = 1.0
        obs_n[:, :, own_s + 2] = 0.5
        obs_n[:, :, own_s + 3] = 0.5
        obs_n[:, :, own_s + 4] = 1.0
        avail_n = np.ones((2, target_n, 6 + target_n), dtype=np.float32)
        avail_n[:, :, 0] = 0.0
        avail_n[:, :, 6 + target_n - 1] = 0.0  # mask last enemy to verify legality

        sr = SinglePolicyRunner(loaded, n_envs=2, device=device)
        sr.reset_envs([0, 1], obs_n, avail_n)
        acts_s = sr.act(obs_n, avail_n, [0, 1], deterministic=True)
        assert acts_s.shape == (2, target_n)
        assert all(avail_n[b, i, acts_s[b, i]] > 0.5 for b in range(2) for i in range(target_n))

        hr = HierarchicalSkillRunner({"S0_base": loaded}, {"default_skill": "S0_base", "regime_rules": [], "phase_rules": []}, "protoss", 2, device)
        hr.reset_envs([0, 1], obs_n, avail_n)
        acts_h = hr.act(obs_n, avail_n, [0, 1], deterministic=True)
        assert acts_h.shape == (2, target_n)

        llm = LLMOnlyPolicyRunner("protoss", n_agents=5)
        llm.reset_envs([0, 1], obs_n, avail_n)
        acts_l = llm.act(obs_n, avail_n, [0, 1], deterministic=True)
        assert acts_l.shape == (2, target_n)

    ckpt_p.unlink(missing_ok=True)


def test_distillation_early_stopping_and_entropy_calibration() -> None:
    torch.manual_seed(11)
    model = EntityCTDEActorCritic(92, 130, 11, 5, race="protoss", hidden_dim=32, entity_dim=24)
    T, N_ep, n_agents = 8, 12, 5
    B = N_ep * n_agents
    obs = torch.randn(T, B, 92) * 0.5
    state = torch.randn(T, B, 130) * 0.5
    avail = torch.ones(T, B, 11)
    avail[:, :, 0] = 0.0
    avail[:, :, 9:] = 0.0  # actions 9, 10 strictly illegal
    la = torch.zeros(T, B, 11)
    aid = torch.eye(n_agents).repeat(N_ep, 1).unsqueeze(0).expand(T, -1, -1).clone()
    # Deterministic legal teacher targets in [1..8]
    act = torch.randint(1, 9, (T, B))
    active = torch.ones(T, B)
    ret = torch.randn(T, B) * 2.0 + 10.0

    res = distill(
        model,
        dict(obs=obs, state=state, avail=avail, la=la, aid=aid, act=act, active=active, ret=ret),
        n_agents=n_agents,
        epochs=10,
        lr=2e-3,
        temperature=1.5,
        patience=3,
        seed=101,
    )
    assert 0.35 <= res["validation_normalized_entropy"] <= 0.65, f"Entropy out of range: {res}"
    assert set(res["train_episode_ids"]).isdisjoint(set(res["validation_episode_ids"]))
    assert np.isfinite(res["validation_ce"]) and np.isfinite(res["validation_v_loss"])
    assert 0.0 <= res["validation_action_acc"] <= 1.0


def test_archive_cards_whole_bundle_parity_and_anti_leakage() -> None:
    arch = BehaviorGridArchive((5, 5))

    def _fake_eval(outcomes, bd_spread, bd_move, reg_w):
        wins = sum(outcomes)
        n = len(outcomes)
        return dict(
            wins=wins,
            n=n,
            win_rate=wins / n,
            ci95=list(wilson_ci(wins, n)),
            mean_return=15.0,
            mean_len=40.0,
            bd_mean=dict(engage_spread=bd_spread, focus_conc=0.6, move_ratio=bd_move, kite_ratio=0.2, engage_dist=0.4),
            by_regime={
                k: dict(n=50, wins=w, win_rate=round(w / 50, 4), ci95=[0.0, 1.0], mean_return=14.0, mean_len=40.0, mean_multi_drop=1.2, mean_wasted_move=0.1)
                for k, w in reg_w.items()
            },
            by_rare={"rare0": dict(n=120, wins=70, win_rate=0.583), "rare1": dict(n=60, wins=36, win_rate=0.6), "rare2p": dict(n=20, wins=8, win_rate=0.4)},
            by_melee={"balanced": dict(n=200, wins=wins, win_rate=wins / n)},
            outcomes=outcomes,
        )

    o0 = [1] * 110 + [0] * 90
    o1 = [0] * 20 + [1] * 124 + [0] * 56
    arch.add_skill(
        "S0_base",
        _fake_eval(o0, 0.20, 0.25, {"compact_no_rare": 36, "compact_with_rare": 28, "spread_no_rare": 20, "spread_with_rare": 26}),
        ckpt_path="/tmp/s0.pt",
        train_meta=dict(regime="in_dist", env_steps_trained=160000, contract_meta={}),
        round_added=0,
    )
    arch.add_skill(
        "S1_spread",
        _fake_eval(o1, 0.45, 0.40, {"compact_no_rare": 22, "compact_with_rare": 28, "spread_no_rare": 40, "spread_with_rare": 34}),
        ckpt_path="/tmp/s1.pt",
        train_meta=dict(regime="pure_reflect", env_steps_trained=80000, contract_meta={"contract_id": "C_spread_cohesion", "target_regime": "spread"}),
        round_added=1,
    )

    qd = arch.compute_qd_metrics()
    assert qd["n_occupied_cells"] == 2 and "cov_ge_45" in qd and "cov_ge_55" in qd and "cov_ge_60" in qd and "cov_ge_65" in qd
    assert qd["oracle_union_wins"] == 144

    g_card = arch.build_grounded_capability_card(round_id=1)
    s_card = arch.build_stale_capability_card(round_id=1, target_char_len=g_card["char_len"])

    # Whole-bundle character parity [0.95, 1.05] & real-word parity & zero empirical leakage
    b_dir = TMP_ROOT / "test_bundles_c1"
    shutil.rmtree(b_dir, ignore_errors=True)
    b_info = export_llm_prompt_bundle(b_dir, "r1", g_card, s_card, ["S0_base", "S1_spread"])
    assert 0.95 <= b_info["compact_ratio"] <= 1.05, f"Compact token parity off: {b_info}"
    assert 0.90 <= b_info["char_ratio"] <= 1.10, f"Pretty char parity off: {b_info}"
    g_txt = Path(b_info["grounded"]).read_text(encoding="utf-8")
    s_txt = Path(b_info["stale"]).read_text(encoding="utf-8")
    s_bundle = json.loads(s_txt)
    assert "neutral_padding" not in s_bundle, "Must not pad stale bundle with blank-space filler!"
    non_ws_g = len("".join(g_txt.split()))
    non_ws_s = len("".join(s_txt.split()))
    non_ws_ratio = non_ws_g / max(1, non_ws_s)
    assert 0.90 <= non_ws_ratio <= 1.10, f"Non-whitespace token proxy ratio out of range: {non_ws_ratio:.3f}"
    for forbidden in ("dev_wins", "dev_wr", "by_regime", "vs_base", "qd_summary", "ci95"):
        assert f'"{forbidden}"' not in json.dumps(s_bundle["capability_card"])
    assert "0.8" not in json.dumps(s_bundle["capability_card"])  # 40/50 = 0.80 must not leak

    # Statistical significance gate in synthesize_grounded_planner
    p_g = synthesize_grounded_planner(g_card, planner_id="P1_grounded", min_win_margin=4, max_p=0.15)
    p_s = synthesize_stale_planner(s_bundle["capability_card"], planner_id="P1_stale")
    assert p_g["verification"]["ok"] and p_s["verification"]["ok"]
    assert p_g["verification"]["verified_pointers"] >= 2

    # Noise rejection check: 1-win difference (23/50 vs 22/50) MUST NOT create a regime rule
    g_noisy = json.loads(json.dumps(g_card))
    for reg in g_noisy["skills"]["S1_spread"]["by_regime"]:
        g_noisy["skills"]["S1_spread"]["by_regime"][reg]["w"] = g_noisy["skills"]["S0_base"]["by_regime"][reg]["w"] + 1
        g_noisy["skills"]["S1_spread"]["by_regime"][reg]["wr"] = g_noisy["skills"]["S1_spread"]["by_regime"][reg]["w"] / 50.0
    g_noisy["skills"]["S1_spread"]["dev_wr"] = 0.50
    p_noisy = synthesize_grounded_planner(g_noisy, planner_id="P_noisy", min_win_margin=4, max_p=0.15)
    assert len(p_noisy["regime_rules"]) == 0, f"Noisy 1-win diff triggered spurious rule: {p_noisy['regime_rules']}"

    c_plan = synthesize_exploration_contracts(g_card, round_next=2, n_slots=2, used_contract_ids=["C_spread_cohesion"])
    assert len(c_plan["contracts"]) == 2
    assert any(c["is_free_exploration"] for c in c_plan["contracts"])
    assert all(c["contract_id"] != "C_spread_cohesion" for c in c_plan["contracts"])
    shutil.rmtree(b_dir, ignore_errors=True)


def test_protocol_strict_restart_and_hash_pairing_rejection() -> None:
    h0 = "a" * 64
    h1 = "b" * 64

    def _ev(wins_list, hashes=(h0, h1), strict=True):
        eps = [
            dict(case_id=f"c{i}", seed=100 + i, initial_state_hash=hashes[i], strict_restart=strict, won=w)
            for i, w in enumerate(wins_list)
        ]
        return dict(win_rate=sum(wins_list) / len(wins_list), episodes=eps)

    e00 = _ev([0, 0])
    e01 = _ev([1, 0])
    e10 = _ev([0, 0])
    e11 = _ev([1, 1])
    e_s = _ev([1, 0])
    assert_paired(e00, e11)
    res = verify_and_summarize_causal_eval(e00, e01, e10, e11, e_s)
    assert abs(res["interaction_term"] - 0.5) < 1e-6
    assert res["upward_grounded_vs_stale_on_Kt"]["net"] == 1

    # Mismatched initial_state_hash MUST raise
    try:
        assert_paired(e00, _ev([1, 1], hashes=(h0, "c" * 64)))
        raise AssertionError("Failed to reject mismatched initial_state_hash")
    except ValueError:
        pass

    # strict_restart=False MUST raise
    try:
        assert_paired(e00, _ev([1, 1], strict=False))
        raise AssertionError("Failed to reject strict_restart=False")
    except ValueError:
        pass


def test_stageable_cli_panels_ood_disjoint_and_contracts() -> None:
    tmp_run = TMP_ROOT / "test_stage_run"
    shutil.rmtree(tmp_run, ignore_errors=True)
    manifest = init_stage_panels(
        tmp_run,
        race="protoss",
        dev_n=10,
        test_n=10,
        ood_spawn_n=10,
        ood_roster_n=10,
        ood_scale_n=8,
        ood_scale_units=6,
        overwrite=True,
    )
    assert len(manifest["panels"]) == 5
    p_roster = load_frozen_panel(Path(manifest["panels"]["test_ood_roster_120"]["path"]))
    p_spawn = load_frozen_panel(Path(manifest["panels"]["test_ood_spawn_120"]["path"]))
    p_scale = load_frozen_panel(Path(manifest["panels"]["test_ood_scale_6v6_8"]["path"]))
    assert assert_ood_disjoint("ood_roster", "protoss", p_roster)["disjoint_verified"]
    assert assert_ood_disjoint("ood_spawn", "protoss", p_spawn)["disjoint_verified"]
    assert assert_ood_disjoint("ood_scale", "protoss", p_scale)["disjoint_verified"]

    # Negative check: passing dev_200 to ood_spawn MUST fail disjointness check
    p_dev = load_frozen_panel(Path(manifest["panels"]["dev_200"]["path"]))
    try:
        assert_ood_disjoint("ood_spawn", "protoss", p_dev)
        raise AssertionError("Failed to reject mixed-spawn panel for ood_spawn")
    except ValueError:
        pass

    # Contracts validation
    fixed = build_fixed_multi_skill_contracts("S0_base", n_slots=3)
    assert validate_contracts_spec(fixed, ["S0_base"])["ok"]
    bad = {"contracts": [{"contract_id": "bad1", "curriculum": "pure_reflect", "parent_skill_id": "S0_base", "reward_expr": "__import__('os')"}]}
    assert not validate_contracts_spec(bad, ["S0_base"])["ok"]
    shutil.rmtree(tmp_run, ignore_errors=True)


def test_clean_smacv2_root_alignment() -> None:
    expected = Path("/home/ubuntu/yunpan/RSI-STAR/baselines/repos/smacv2")
    assert SMACV2_ROOT == expected, f"config.SMACV2_ROOT mismatch: {SMACV2_ROOT}"
    assert Path(sc2_worker_proc.SMACV2_ROOT) == expected, f"sc2_worker_proc.SMACV2_ROOT mismatch"


def main() -> None:
    tests = [
        test_stats,
        test_ood_and_pure_curriculum_factories,
        test_obs_layout_and_public_parser,
        test_reward_sandbox_security_and_caps,
        test_shadow_gru_hierarchical_runner_and_2x2_fallback,
        test_entity_cross_scale_5v5_to_6v6_and_8v8_and_equivariance,
        test_distillation_early_stopping_and_entropy_calibration,
        test_archive_cards_whole_bundle_parity_and_anti_leakage,
        test_protocol_strict_restart_and_hash_pairing_rejection,
        test_stageable_cli_panels_ood_disjoint_and_contracts,
        test_clean_smacv2_root_alignment,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}", flush=True)
    print(f"ALL {len(tests)}/{len(tests)} PAPER_COEV V2 CPU UNIT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
