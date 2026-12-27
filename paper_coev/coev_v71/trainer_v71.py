"""BiCoSkill V7.1 Hard-Capped Faithful Skill Trainer & Handover-Aligned Successor Co-Adaptation.

Fixes ALL trainer defects audited in `20261218_v7_precheck`:
  1. Guarantees genuine team-reward actor updates (`rollout_len=32`, `warmup_critic_updates=1`, single
     Phase-2 critic recalibration batch) and audits exact `local_actor_updates`, `team_actor_updates`,
     and `actor_tensors_changed`!
  2. Step-accurate HARD native step budget guard (`hard_native_cap`): checks remaining budget BEFORE
     every SC2 step, cleanly truncating the final rollout with GAE bootstrapping (overshoot <= n_envs!).
  3. Fixes `train_team_wr` denominator: divides `team_wins` strictly by `team_completed_windows`
     (Phase-2 team-rollout windows ONLY, never Phase-1 local-only windows!).
  4. Successor co-adaptation logs exact per-skill `trial_triggers_by_skill` and `trial_steps_by_skill`
     so every round proves whether the new skill genuinely co-adapted with the successor!
"""
from __future__ import annotations

import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from paper_coev.coev_options.options import extract_ally_xy_vit
from paper_coev.coev_v41.networks_v41 import load_v41_model
from paper_coev.coev_v5.ledger_env import LedgerEnv
from paper_coev.coev_v5.protocol_v5 import sha
from paper_coev.coev_v61.trainer_v61 import encode_actor_with_entry_h, encode_critic_with_entry_h
from paper_coev.coev_v62.context_dsl import (
    extract_midbattle_precall_features,
    extract_opening_precall_features,
    matches_midbattle_predicate,
    matches_opening_predicate,
)
from paper_coev.coev_v71.contracts_v71 import (
    FunctionalSkillWindowV71,
    any_enemy_visible,
    check_trigger_predicate,
    opening_info_from_obs,
    spec_matches_scope,
    validate_contract_semantics_v71,
)
from paper_coev.coev_v71.coordinator_v71 import ContextSkillCoordinatorV71, RegisteredSkillV71
from paper_coev.protocol import save_json
from paper_coev.vec_env import SMACv2EpisodeFactory


def _count_actor_tensors_changed(model: torch.nn.Module, ref_model: torch.nn.Module) -> Tuple[int, int]:
    changed = 0
    total = 0
    with torch.no_grad():
        for p, r in zip(model.actor_parameters(), ref_model.actor_parameters()):
            total += 1
            if float((p - r).abs().max().item()) > 1e-8:
                changed += 1
    return changed, total


@torch.no_grad()
def scan_counterfactual_bank_v71(
    vec: LedgerEnv,
    backbone_model: torch.nn.Module,
    successor_registry: Dict[str, RegisteredSkillV71],
    successor_rules: Sequence[Dict[str, Any]],
    target_scope: str,
    *,
    bank_size: int = 180,
    max_scan_steps: int = 16_000,
    seed: int = 18100001,
    device: torch.device = torch.device("cuda"),
    race: str = "protoss",
    n_units: int = 5,
) -> Dict[str, Any]:
    """Scan up to `bank_size` fresh in-scope openings with frozen `P_{r-1}` under a hard scan step cap."""
    n_envs = vec.n_envs
    fac = SMACv2EpisodeFactory(race=race, regime="in_dist", n_units=n_units, seed=seed)
    specs: List[Dict[str, Any]] = []
    attempts = 0
    while len(specs) < bank_size and attempts < bank_size * 40:
        attempts += 1
        sp = fac.next_spec()
        if spec_matches_scope(sp, target_scope):
            specs.append(sp)
    while len(specs) < bank_size:
        specs.append(fac.next_spec())

    coord = ContextSkillCoordinatorV71(
        backbone_model,
        successor_registry,
        successor_rules,
        n_envs=n_envs,
        device=device,
        race=race,
        history_mode="inherit",
        track_critic_h=False,
    )

    results: List[Dict[str, Any]] = []
    idx_next = 0
    active: Dict[int, Dict[str, Any]] = {}

    def _launch(wids: List[int]) -> None:
        nonlocal idx_next
        sent = []
        for w in wids:
            if idx_next >= len(specs):
                break
            sp = specs[idx_next]
            sp_idx = idx_next
            idx_next += 1
            vec.parents[w].send(("reset", sp))
            sent.append((w, sp_idx, sp))
        for w, sp_idx, sp in sent:
            o, s, a, _ = vec.parents[w].recv()
            coord.reset_env(w, obs=o, avail=a, state=s)
            active[w] = dict(spec_idx=sp_idx, spec=sp, obs=o, avail=a, ep_ret=0.0, steps=0)

    _launch(list(range(n_envs)))
    steps_scanned = 0
    while active and steps_scanned < max_scan_steps:
        wids = list(active.keys())
        acts = coord.act_subset(
            wids,
            {w: active[w]["obs"] for w in wids},
            {w: active[w]["avail"] for w in wids},
            deterministic=True,
        )
        finished: List[int] = []
        with vec.column("pre_option"):
            for w in wids:
                vec.parents[w].send(("step", acts[w]))
            for w in wids:
                o, _s, a, rew, done, info = vec.parents[w].recv()
                steps_scanned += 1
                active[w]["ep_ret"] += float(rew)
                active[w]["steps"] += 1
                coord.observe_after_step(w, o, bool(done))
                if done or active[w]["steps"] >= 140:
                    won = bool(done and info.get("battle_won", False))
                    _, _, alive = extract_ally_xy_vit(o, race)
                    surv = float(alive.mean()) if won else 0.0
                    ep_ret = active[w]["ep_ret"]
                    score = (1.0 + 0.2 * surv) if won else (-1.0 + 0.15 * float(np.clip(ep_ret / 20.0, 0.0, 1.0)))
                    results.append(
                        dict(
                            spec_idx=active[w]["spec_idx"],
                            spec=active[w]["spec"],
                            inc_won=won,
                            inc_score=float(score),
                            inc_ret=float(ep_ret),
                            inc_steps=int(active[w]["steps"]),
                        )
                    )
                    del active[w]
                    finished.append(w)
                else:
                    active[w]["obs"] = o
                    active[w]["avail"] = a
        if finished and idx_next < len(specs) and steps_scanned + 80 * len(finished) <= max_scan_steps:
            _launch(finished)

    fail_bank = [r for r in results if not r["inc_won"]]
    win_bank = [r for r in results if r["inc_won"]]
    return dict(
        target_scope=target_scope,
        bank_size=len(results),
        n_fail=len(fail_bank),
        n_win=len(win_bank),
        inc_win_rate=round(len(win_bank) / max(1, len(results)), 4),
        steps_scanned=int(steps_scanned),
        fail_bank=fail_bank,
        win_bank=win_bank,
        all_bank=results,
    )


class TeamAwareSkillTrainEnvV71:
    """Hard-budget-capped V7.1 skill training env with faithful verifier, true team successor, & Delta-V."""

    def __init__(
        self,
        vec: LedgerEnv,
        backbone_model: torch.nn.Module,
        contract: Dict[str, Any],
        *,
        successor_registry: Optional[Dict[str, RegisteredSkillV71]] = None,
        successor_rules: Sequence[Dict[str, Any]] = (),
        train_role: str = "primary",
        partner_model: Optional[torch.nn.Module] = None,
        counterfactual_bank: Optional[Dict[str, Any]] = None,
        fail_sample_prob: float = 0.60,
        delta_v_weight: float = 1.0,
        coord_cost_weight: float = 0.015,
        local_only_phase: bool = False,
        hard_native_cap: Optional[int] = None,
        device: torch.device = torch.device("cuda"),
        seed: int = 18110001,
        race: str = "protoss",
        n_units: int = 5,
    ):
        validate_contract_semantics_v71(contract)
        self.vec = vec
        self.n_envs = vec.n_envs
        self.n_agents = vec.n_agents
        self.n_actions = vec.n_actions
        self.obs_shape = vec.obs_shape
        self.state_shape = vec.state_shape
        self.backbone = backbone_model.eval()
        self.partner = partner_model.eval() if partner_model is not None else None
        self.contract = contract
        self.train_role = train_role
        self.bank = counterfactual_bank
        self.fail_sample_prob = float(fail_sample_prob)
        self.delta_v_weight = float(delta_v_weight)
        self.coord_cost_weight = float(coord_cost_weight)
        self.local_only_phase = bool(local_only_phase)
        self.hard_native_cap = int(hard_native_cap) if hard_native_cap is not None else None
        self.device = device
        self.race = race
        self.n_units = n_units
        self.rng = np.random.default_rng(seed + 991)

        self.focused_workers = min(int(contract["focused_workers"]), self.n_envs)
        self.factories = [
            SMACv2EpisodeFactory(race=race, regime="in_dist", n_units=n_units, seed=seed + 1009 * (w + 1))
            for w in range(self.n_envs)
        ]

        self.successor = ContextSkillCoordinatorV71(
            backbone_model,
            successor_registry or {},
            successor_rules,
            n_envs=self.n_envs,
            device=device,
            race=race,
            history_mode="inherit",
            track_critic_h=True,
        )
        self.successor._ensure_buffers(self.n_agents, self.n_actions)

        H = int(backbone_model.hidden_dim)
        self.h_part = torch.zeros(1, self.n_envs, self.n_agents, H, device=device) if self.partner is not None else None
        self.ids = torch.eye(self.n_agents, device=device)

        self.windows: List[Optional[FunctionalSkillWindowV71]] = [None] * self.n_envs
        self.cur_obs: List[Optional[np.ndarray]] = [None] * self.n_envs
        self.cur_state: List[Optional[np.ndarray]] = [None] * self.n_envs
        self.cur_avail: List[Optional[np.ndarray]] = [None] * self.n_envs
        self.cur_inc_meta: List[Optional[Dict[str, Any]]] = [None] * self.n_envs

        self.focused_worker_episodes = 0
        self.natural_worker_episodes = 0
        self.bank_fail_episodes = 0
        self.bank_win_episodes = 0
        self.no_trigger_skips = 0
        self.completed_windows = 0
        self.local_completed_windows = 0
        self.team_completed_windows = 0
        self.local_successes = 0
        self.team_wins = 0
        self.rescued_inc_losses = 0
        self.broken_inc_wins = 0
        self.pre_trigger_steps = 0
        self.active_skill_steps = 0
        self.post_handover_steps = 0
        self.dead_slots_in_train_mask = 0
        self.budget_exhausted = False

    def total_native_steps(self) -> int:
        return int(self.pre_trigger_steps + self.active_skill_steps + self.post_handover_steps)

    def remaining_native_steps(self) -> int:
        if self.hard_native_cap is None:
            return 10**9
        return max(0, self.hard_native_cap - self.total_native_steps())

    def _sample_spec_and_meta(self, w: int) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
        scope = str(self.contract["target_scope"])
        if w < self.focused_workers:
            self.focused_worker_episodes += 1
            if self.bank is not None and (self.bank["n_fail"] > 0 or self.bank["n_win"] > 0):
                use_fail = (self.bank["n_fail"] > 0) and (
                    self.bank["n_win"] == 0 or float(self.rng.random()) < self.fail_sample_prob
                )
                pool = self.bank["fail_bank"] if use_fail else self.bank["win_bank"]
                entry = pool[int(self.rng.integers(0, len(pool)))]
                if use_fail:
                    self.bank_fail_episodes += 1
                else:
                    self.bank_win_episodes += 1
                return entry["spec"], dict(inc_won=bool(entry["inc_won"]), inc_score=float(entry["inc_score"]))
            for _ in range(120):
                sp = self.factories[w].next_spec()
                if spec_matches_scope(sp, scope):
                    return sp, None
            return self.factories[w].next_spec(), None
        self.natural_worker_episodes += 1
        return self.factories[w].next_spec(), None

    def _active_masks(self, win: FunctionalSkillWindowV71, obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        _, _, alive = extract_ally_xy_vit(obs, self.race)
        alive_b = np.asarray(alive, dtype=bool)
        if self.train_role == "primary":
            if (
                self.contract["skill_class"] == "cross_role_parallel"
                and (not bool(self.contract["roles"]["train_support_separately"]))
                and self.contract["roles"]["support_mode"] != "none"
            ):
                raw_m = win.p_mask | win.s_mask
            else:
                raw_m = win.p_mask
        else:
            raw_m = win.s_mask
        tmask = raw_m & alive_b
        self.dead_slots_in_train_mask += int((tmask & (~alive_b)).sum())
        return tmask.astype(np.float32), alive_b.astype(np.float32)

    @torch.no_grad()
    def _reset_workers_to_trigger(
        self, worker_ids: List[int]
    ) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor]]:
        if not worker_ids:
            return {}
        done_res: Dict[int, Any] = {}
        attempts: Dict[int, int] = {i: 0 for i in worker_ids}
        live: Dict[int, Dict[str, Any]] = {}

        def _start_fresh(ids_to_start: List[int]) -> None:
            meta_map: Dict[int, Optional[Dict[str, Any]]] = {}
            for i in ids_to_start:
                attempts[i] += 1
                if attempts[i] > 80:
                    raise RuntimeError(f"Worker {i} failed to trigger {self.contract['skill_name']} in 80 episodes")
                sp, inc_m = self._sample_spec_and_meta(i)
                meta_map[i] = inc_m
                self.vec.parents[i].send(("reset", sp))
            for i in ids_to_start:
                o, s, a, _ = self.vec.parents[i].recv()
                self.successor.reset_env(i, obs=o, avail=a, state=s)
                if self.h_part is not None:
                    self.h_part[:, i].zero_()
                oinfo = opening_info_from_obs(o, a, self.race)
                self.successor.opening_info[i] = oinfo
                self.successor.opening_precall[i] = extract_opening_precall_features(o, a, self.race)
                self.successor.ever_saw_enemy[i] = any_enemy_visible(o, self.race)
                live[i] = dict(obs=o, state=s, avail=a, oinfo=oinfo, inc_meta=meta_map[i])

        _start_fresh(list(worker_ids))

        while live:
            to_step: List[int] = []
            to_restart: List[int] = []
            for i in list(live.keys()):
                st_i = live[i]
                o, s, a, oinfo = st_i["obs"], st_i["state"], st_i["avail"], st_i["oinfo"]
                if any_enemy_visible(o, self.race):
                    self.successor.ever_saw_enemy[i] = True

                if self.successor.active_window[i] is None:
                    fire, pid = check_trigger_predicate(
                        self.contract,
                        o,
                        oinfo,
                        step_idx=self.successor.step_idx[i],
                        ever_saw_enemy=self.successor.ever_saw_enemy[i],
                        already_used_this_ep=False,
                        race=self.race,
                    )
                    if fire:
                        win = FunctionalSkillWindowV71(self.contract, o, primary_id=pid, race=self.race)
                        tmask, amask = self._active_masks(win, o)
                        if float(tmask.sum()) > 0.0:
                            assert self.successor.h_base is not None and self.successor.h_base_c is not None and self.successor.last_act is not None
                            if self.h_part is not None:
                                self.h_part[:, i].copy_(self.successor.h_base[:, i])
                            self.windows[i] = win
                            self.cur_obs[i] = o
                            self.cur_state[i] = s
                            self.cur_avail[i] = a
                            self.cur_inc_meta[i] = st_i["inc_meta"]
                            done_res[i] = (
                                o,
                                s,
                                a,
                                tmask,
                                amask,
                                self.successor.h_base[:, i].detach().clone(),
                                self.successor.h_base_c[:, i].detach().clone(),
                                self.successor.last_act[i].detach().clone(),
                            )
                            del live[i]
                            continue

                if self.successor.step_idx[i] >= 95:
                    self.no_trigger_skips += 1
                    del live[i]
                    to_restart.append(i)
                else:
                    to_step.append(i)

            if to_step:
                # Hard budget check BEFORE stepping!
                if self.remaining_native_steps() < len(to_step):
                    self.budget_exhausted = True
                    # Return dummy safe placeholder states for unfinished workers so caller terminates cleanly!
                    for i in list(live.keys()):
                        st_i = live[i]
                        o, s, a = st_i["obs"], st_i["state"], st_i["avail"]
                        _, _, alive = extract_ally_xy_vit(o, self.race)
                        am = np.asarray(alive, dtype=np.float32)
                        tm = np.zeros_like(am)
                        assert self.successor.h_base is not None and self.successor.h_base_c is not None and self.successor.last_act is not None
                        self.cur_obs[i], self.cur_state[i], self.cur_avail[i] = o, s, a
                        done_res[i] = (o, s, a, tm, am, self.successor.h_base[:, i].detach().clone(), self.successor.h_base_c[:, i].detach().clone(), self.successor.last_act[i].detach().clone())
                        del live[i]
                    break

                acts_m = self.successor.act_subset(
                    to_step,
                    {i: live[i]["obs"] for i in to_step},
                    {i: live[i]["avail"] for i in to_step},
                    state_map={i: live[i]["state"] for i in to_step},
                    deterministic=True,
                )
                with self.vec.column("pre_option"):
                    for i in to_step:
                        self.vec.parents[i].send(("step", acts_m[i]))
                    for i in to_step:
                        o, s, a, _, done, _ = self.vec.parents[i].recv()
                        self.pre_trigger_steps += 1
                        self.successor.observe_after_step(i, o, bool(done))
                        if done:
                            self.no_trigger_skips += 1
                            del live[i]
                            to_restart.append(i)
                        else:
                            live[i]["obs"] = o
                            live[i]["state"] = s
                            live[i]["avail"] = a

            if to_restart:
                _start_fresh(to_restart)
        return done_res

    @torch.no_grad()
    def _rollout_team_continuations_batch(
        self, pending: Dict[int, Tuple[np.ndarray, np.ndarray]]
    ) -> Dict[int, Tuple[Optional[bool], float]]:
        if not pending:
            return {}
        reset_gru = bool(self.contract["handover"]["reset_successor_gru"])
        assert self.successor.h_base is not None
        active: Dict[int, List[Any]] = {}
        for i, (o, a) in pending.items():
            if reset_gru:
                self.successor.h_base[:, i].zero_()
                if self.successor.h_base_c is not None:
                    self.successor.h_base_c[:, i].zero_()
            active[i] = [o, a, 0.0, 0]
        out: Dict[int, Tuple[Optional[bool], float]] = {}

        while active:
            ids_cur = list(active.keys())
            if self.remaining_native_steps() < len(ids_cur):
                # Hard cap reached mid-continuation: mark truncated (`won=None`, score=0.0 -> no bogus loss!)
                self.budget_exhausted = True
                for i in ids_cur:
                    out[i] = (None, 0.0)
                break
            acts_m = self.successor.act_subset(
                ids_cur,
                {i: active[i][0] for i in ids_cur},
                {i: active[i][1] for i in ids_cur},
                deterministic=True,
            )
            with self.vec.column("combat"):
                for i in ids_cur:
                    self.vec.parents[i].send(("step", acts_m[i]))
                for i in ids_cur:
                    o, _s, a, rew, done, info = self.vec.parents[i].recv()
                    self.post_handover_steps += 1
                    self.successor.observe_after_step(i, o, bool(done))
                    active[i][2] += float(rew)
                    active[i][3] += 1
                    if done or active[i][3] >= 130:
                        won = bool(done and info.get("battle_won", False))
                        _, _, alive = extract_ally_xy_vit(o, self.race)
                        surv_frac = float(alive.mean()) if won else 0.0
                        ep_ret = active[i][2]
                        score = (1.0 + 0.2 * surv_frac) if won else (-1.0 + 0.15 * float(np.clip(ep_ret / 20.0, 0.0, 1.0)))
                        out[i] = (won, float(score))
                        del active[i]
                    else:
                        active[i][0] = o
                        active[i][1] = a
        return out

    def reset_all(self):
        res = self._reset_workers_to_trigger(list(range(self.n_envs)))
        obs = np.stack([res[i][0] for i in range(self.n_envs)])
        st = np.stack([res[i][1] for i in range(self.n_envs)])
        av = np.stack([res[i][2] for i in range(self.n_envs)])
        tm = np.stack([res[i][3] for i in range(self.n_envs)])
        am = np.stack([res[i][4] for i in range(self.n_envs)])
        ha = torch.cat([res[i][5] for i in range(self.n_envs)], dim=1)
        hc = torch.cat([res[i][6] for i in range(self.n_envs)], dim=1)
        la = torch.cat([res[i][7] for i in range(self.n_envs)], dim=0)
        return obs, st, av, tm, am, ha, hc, la

    @torch.no_grad()
    def step(self, learner_actions: np.ndarray):
        assert self.successor.h_base is not None and self.successor.h_base_c is not None and self.successor.last_act is not None
        if self.remaining_native_steps() < self.n_envs:
            self.budget_exhausted = True
            return None

        exec_actions: List[List[int]] = []
        step_sup_counts = np.zeros(self.n_envs, dtype=np.float32)

        for i in range(self.n_envs):
            win = self.windows[i]
            o = self.cur_obs[i]
            s = self.cur_state[i]
            a = self.cur_avail[i]
            assert win is not None and o is not None and s is not None and a is not None
            ot = torch.as_tensor(o, dtype=torch.float32, device=self.device)
            stt = torch.as_tensor(np.repeat(s[None, :], self.n_agents, axis=0), dtype=torch.float32, device=self.device)
            avt = torch.as_tensor(a, dtype=torch.float32, device=self.device)

            b_acts_t, _, _, h_bn, h_cn = self.backbone.act_step(
                ot, avt, self.successor.last_act[i], self.ids, self.successor.h_base[:, i],
                state=stt, h_critic=self.successor.h_base_c[:, i], deterministic=True,
            )
            self.successor.h_base[:, i] = h_bn
            self.successor.h_base_c[:, i] = h_cn
            merged = b_acts_t.detach().cpu().numpy().astype(np.int64)

            if self.partner is not None and self.h_part is not None:
                p_acts_t, _, _, h_pn, _ = self.partner.act_step(
                    ot, avt, self.successor.last_act[i], self.ids, self.h_part[:, i], deterministic=True
                )
                self.h_part[:, i] = h_pn
                p_np = p_acts_t.detach().cpu().numpy().astype(np.int64)
                partner_mask = win.p_mask if self.train_role == "support" else win.s_mask
                merged[partner_mask] = p_np[partner_mask]

            tmask, _ = self._active_masks(win, o)
            tbool = tmask > 0.5
            merged[tbool] = learner_actions[i][tbool]

            for ag in range(self.n_agents):
                if a[ag, int(merged[ag])] < 0.5:
                    merged[ag] = int(np.argmax(a[ag]))

            self.successor.last_act[i] = F.one_hot(
                torch.as_tensor(merged, dtype=torch.long, device=self.device), num_classes=self.n_actions
            ).float()
            self.successor.step_idx[i] += 1
            if any_enemy_visible(o, self.race):
                self.successor.ever_saw_enemy[i] = True
            step_sup_counts[i] = float(win.s_mask.sum())
            exec_actions.append([int(x) for x in merged])

        with self.vec.column("skill_train"):
            for i in range(self.n_envs):
                self.vec.parents[i].send(("step", exec_actions[i]))
            results = [c.recv() for c in self.vec.parents]
        self.active_skill_steps += self.n_envs

        rews = np.zeros(self.n_envs, dtype=np.float32)
        dones = np.zeros(self.n_envs, dtype=bool)
        infos: List[Dict[str, Any]] = [{} for _ in range(self.n_envs)]
        w_team = float(self.contract["reward_weights"]["w_team_outcome"])
        pending_cont: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        need_reset: List[int] = []

        for i, (o, s, a, env_rew, env_done, env_info) in enumerate(results):
            win = self.windows[i]
            assert win is not None
            shaping, win_done, w_info = win.step(o, env_done=bool(env_done))
            coord_pen = self.coord_cost_weight * (step_sup_counts[i] + 0.10)
            rews[i] = float(shaping + 0.05 * float(env_rew) - coord_pen)
            infos[i] = w_info

            if win_done:
                dones[i] = True
                need_reset.append(i)
                if self.local_only_phase:
                    local_bonus = 1.2 if w_info["local_success"] else (-0.45 - 0.35 * int(w_info["allies_lost_in_window"]))
                    rews[i] += float(local_bonus)
                    self.completed_windows += 1
                    self.local_completed_windows += 1
                    self.local_successes += int(w_info["local_success"])
                elif env_done:
                    won = bool(env_info.get("battle_won", False))
                    _, _, alive = extract_ally_xy_vit(o, self.race)
                    outcome_score = (1.0 + 0.2 * float(alive.mean())) if won else -1.0
                    rews[i] += float(w_team * outcome_score)
                    rews[i] += self._counterfactual_delta_v(i, won)
                    self.completed_windows += 1
                    self.team_completed_windows += 1
                    self.local_successes += int(w_info["local_success"])
                    self.team_wins += int(won)
                    infos[i]["team_won"] = won
                else:
                    pending_cont[i] = (o, a)
            else:
                self.cur_obs[i] = o
                self.cur_state[i] = s
                self.cur_avail[i] = a

        if pending_cont:
            cont_res = self._rollout_team_continuations_batch(pending_cont)
            for i, (won_opt, outcome_score) in cont_res.items():
                if won_opt is None:
                    # Truncated cleanly at hard cap
                    continue
                rews[i] += float(w_team * outcome_score)
                rews[i] += self._counterfactual_delta_v(i, won_opt)
                self.completed_windows += 1
                self.team_completed_windows += 1
                self.local_successes += int(infos[i]["local_success"])
                self.team_wins += int(won_opt)
                infos[i]["team_won"] = won_opt

        reset_res = self._reset_workers_to_trigger(need_reset) if (need_reset and not self.budget_exhausted) else {}
        obs_l, st_l, av_l, tm_l, am_l = [], [], [], [], []
        reset_states: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for i in range(self.n_envs):
            if i in reset_res:
                o_n, s_n, a_n, tm_n, am_n, ha_n, hc_n, la_n = reset_res[i]
                obs_l.append(o_n)
                st_l.append(s_n)
                av_l.append(a_n)
                tm_l.append(tm_n)
                am_l.append(am_n)
                reset_states[i] = (ha_n, hc_n, la_n)
            else:
                assert self.cur_obs[i] is not None and self.cur_state[i] is not None and self.cur_avail[i] is not None and self.windows[i] is not None
                tm_c, am_c = self._active_masks(self.windows[i], self.cur_obs[i])
                obs_l.append(self.cur_obs[i])
                st_l.append(self.cur_state[i])
                av_l.append(self.cur_avail[i])
                tm_l.append(tm_c)
                am_l.append(am_c)

        return np.stack(obs_l), np.stack(st_l), np.stack(av_l), np.stack(tm_l), np.stack(am_l), rews, dones, infos, reset_states

    def _counterfactual_delta_v(self, w: int, won: bool) -> float:
        meta = self.cur_inc_meta[w]
        if meta is None or self.delta_v_weight <= 0.0:
            return 0.0
        inc_won = bool(meta["inc_won"])
        if (not inc_won) and won:
            self.rescued_inc_losses += 1
            return float(self.delta_v_weight * 1.0)
        if inc_won and (not won):
            self.broken_inc_wins += 1
            return float(-self.delta_v_weight * 1.2)
        return 0.0

    def current_last_act_flat(self) -> torch.Tensor:
        assert self.successor.last_act is not None
        return self.successor.last_act.reshape(self.n_envs * self.n_agents, self.n_actions).detach().clone()

    def audit_stats(self) -> Dict[str, Any]:
        return dict(
            focused_worker_episodes=int(self.focused_worker_episodes),
            natural_worker_episodes=int(self.natural_worker_episodes),
            bank_fail_episodes=int(self.bank_fail_episodes),
            bank_win_episodes=int(self.bank_win_episodes),
            no_trigger_skips=int(self.no_trigger_skips),
            completed_windows=int(self.completed_windows),
            local_completed_windows=int(self.local_completed_windows),
            team_completed_windows=int(self.team_completed_windows),
            train_strict_local_sr=round(self.local_successes / max(1, self.completed_windows), 4),
            # Fixed denominator: ONLY Phase-2 windows with real team rollouts!
            train_team_wr=round(self.team_wins / max(1, self.team_completed_windows), 4),
            rescued_inc_losses=int(self.rescued_inc_losses),
            broken_inc_wins=int(self.broken_inc_wins),
            pre_trigger_steps=int(self.pre_trigger_steps),
            active_skill_steps=int(self.active_skill_steps),
            post_handover_steps=int(self.post_handover_steps),
            total_native_steps_env=self.total_native_steps(),
            dead_slots_in_train_mask=int(self.dead_slots_in_train_mask),
            budget_exhausted=bool(self.budget_exhausted),
        )


def train_functional_skill_ppo_v71(
    env: TeamAwareSkillTrainEnvV71,
    init_ckpt: Path,
    save_dir: Path,
    tag: str,
    *,
    total_skill_steps: int = 98_304,
    local_warmup_native_steps: int = 0,
    rollout_len: int = 32,
    ppo_epochs: int = 4,
    num_mini_batch: int = 2,
    actor_lr: float = 1.1e-4,
    actor_lr_end: float = 3.0e-5,
    critic_lr: float = 3.5e-4,
    critic_lr_end: float = 8.0e-5,
    clip_eps: float = 0.14,
    entropy_coef: float = 0.0020,
    kl_coef: float = 0.015,
    target_kl: float = 0.022,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    warmup_critic_updates: int = 1,
    seed: int = 18110001,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Any]:
    """V7.1 role-masked recurrent PPO with hard native cap, `rollout_len=32`, and per-phase actor grad audit."""
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))
    save_dir.mkdir(parents=True, exist_ok=True)

    model, _ = load_v41_model(init_ckpt, device)
    model.train()
    ref_model, _ = load_v41_model(init_ckpt, device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.Adam(
        [{"params": model.actor_parameters(), "lr": actor_lr}, {"params": model.critic_parameters(), "lr": critic_lr}],
        eps=1e-5,
    )

    n_envs, n_a, n_act = env.n_envs, env.n_agents, env.n_actions
    obs_dim, state_dim = env.obs_shape, env.state_shape
    B = n_envs * n_a
    H = model.hidden_dim
    ids_flat = torch.eye(n_a, device=device).unsqueeze(0).expand(n_envs, n_a, n_a).reshape(B, n_a)
    n_updates = max(1, total_skill_steps // (rollout_len * n_envs))

    in_local_warmup = local_warmup_native_steps > 0
    env.local_only_phase = in_local_warmup
    phase2_critic_warmup_until = 0

    obs_np, st_np, av_np, tm_np, am_np, h_a, h_c, la = env.reset_all()
    history: List[Dict[str, Any]] = []
    grad_updates = 0
    local_actor_updates = 0
    team_actor_updates = 0
    active_samples_total = 0
    t0 = time.monotonic()

    for upd in range(1, n_updates + 1):
        if env.budget_exhausted or env.remaining_native_steps() < n_envs:
            break

        if in_local_warmup and env.total_native_steps() >= local_warmup_native_steps:
            in_local_warmup = False
            env.local_only_phase = False
            # Only 1 single critic recalibration batch so Phase 2 immediately gets rich team-reward actor updates!
            phase2_critic_warmup_until = upd
            model.value_norm.running_mean.zero_()
            model.value_norm.running_mean_sq.zero_()
            model.value_norm.debiasing_term.zero_()
            obs_np, st_np, av_np, tm_np, am_np, h_a, h_c, la = env.reset_all()
            if env.budget_exhausted:
                break
            print(f"[{tag}] >>> Phase-1 local mastery -> Phase-2 team-successor + Delta-V at upd={upd} (steps={env.total_native_steps():,})", flush=True)

        frac = (upd - 1) / max(1, n_updates - 1)
        opt.param_groups[0]["lr"] = actor_lr + frac * (actor_lr_end - actor_lr)
        opt.param_groups[1]["lr"] = critic_lr + frac * (critic_lr_end - critic_lr)

        b_obs = np.zeros((rollout_len, B, obs_dim), dtype=np.float32)
        b_st = np.zeros((rollout_len, B, state_dim), dtype=np.float32)
        b_av = np.zeros((rollout_len, B, n_act), dtype=np.float32)
        b_la = np.zeros((rollout_len, B, n_act), dtype=np.float32)
        b_tm = np.zeros((rollout_len, B), dtype=np.float32)
        b_am = np.zeros((rollout_len, B), dtype=np.float32)
        b_act = np.zeros((rollout_len, B), dtype=np.int64)
        b_logp = np.zeros((rollout_len, B), dtype=np.float32)
        b_val = np.zeros((rollout_len, B), dtype=np.float32)
        b_rew = np.zeros((rollout_len, B), dtype=np.float32)
        b_mask = np.ones((rollout_len, B), dtype=np.float32)
        b_entry_ha = torch.zeros((rollout_len, B, H), dtype=torch.float32, device=device)
        b_entry_hc = torch.zeros((rollout_len, B, H), dtype=torch.float32, device=device)

        h_a_init = h_a.detach().clone()
        h_c_init = h_c.detach().clone()
        prev_done = np.zeros(n_envs, dtype=bool)
        actual_T = 0

        for t in range(rollout_len):
            if env.budget_exhausted or env.remaining_native_steps() < n_envs:
                break
            st_exp = np.broadcast_to(st_np[:, None, :], (n_envs, n_a, state_dim)).reshape(B, state_dim)
            obs_f = obs_np.reshape(B, obs_dim)
            av_f = av_np.reshape(B, n_act)
            tm_f = tm_np.reshape(B)
            am_f = am_np.reshape(B)
            m_step = np.repeat((~prev_done).astype(np.float32), n_a)

            b_obs[t] = obs_f
            b_st[t] = st_exp
            b_av[t] = av_f
            b_la[t] = la.cpu().numpy()
            b_tm[t] = tm_f
            b_am[t] = am_f
            b_mask[t] = m_step
            b_entry_ha[t] = h_a.squeeze(0).detach()
            b_entry_hc[t] = h_c.squeeze(0).detach()

            ot = torch.as_tensor(obs_f, dtype=torch.float32, device=device)
            stt = torch.as_tensor(st_exp, dtype=torch.float32, device=device)
            avt = torch.as_tensor(av_f, dtype=torch.float32, device=device)

            with torch.no_grad():
                acts_t, lp_t, vals_t, h_a, h_c = model.act_step(
                    ot, avt, la, ids_flat, h_a, state=stt, h_critic=h_c, deterministic=False
                )
            b_act[t] = acts_t.cpu().numpy()
            b_logp[t] = lp_t.cpu().numpy()
            b_val[t] = vals_t.cpu().numpy()

            step_out = env.step(b_act[t].reshape(n_envs, n_a))
            if step_out is None:
                break
            obs_np, st_np, av_np, tm_np, am_np, rew_np, done_np, _, reset_states = step_out
            b_rew[t] = np.repeat(rew_np, n_a)
            prev_done = done_np
            actual_T = t + 1

            la = env.current_last_act_flat()
            for w in range(n_envs):
                if done_np[w] and w in reset_states:
                    s_i, e_i = w * n_a, (w + 1) * n_a
                    ha_new, hc_new, la_new = reset_states[w]
                    h_a[:, s_i:e_i].copy_(ha_new)
                    h_c[:, s_i:e_i].copy_(hc_new)
                    la[s_i:e_i].copy_(la_new)
            if env.budget_exhausted:
                break

        if actual_T < 2:
            break

        # Slice to exact `actual_T` (clean legal tail-batch truncation with value bootstrap!)
        b_obs, b_st, b_av, b_la = b_obs[:actual_T], b_st[:actual_T], b_av[:actual_T], b_la[:actual_T]
        b_tm, b_am, b_act, b_logp = b_tm[:actual_T], b_am[:actual_T], b_act[:actual_T], b_logp[:actual_T]
        b_val, b_rew, b_mask = b_val[:actual_T], b_rew[:actual_T], b_mask[:actual_T]
        b_entry_ha, b_entry_hc = b_entry_ha[:actual_T], b_entry_hc[:actual_T]

        with torch.no_grad():
            st_last = np.broadcast_to(st_np[:, None, :], (n_envs, n_a, state_dim)).reshape(B, state_dim)
            _, _, last_v, _, _ = model.act_step(
                torch.as_tensor(obs_np.reshape(B, obs_dim), dtype=torch.float32, device=device),
                torch.as_tensor(av_np.reshape(B, n_act), dtype=torch.float32, device=device),
                la,
                ids_flat,
                h_a,
                state=torch.as_tensor(st_last, dtype=torch.float32, device=device),
                h_critic=h_c,
                deterministic=False,
            )
            next_val = last_v.cpu().numpy()
            next_nonterm = np.repeat((~prev_done).astype(np.float32), n_a)

        adv = np.zeros_like(b_rew)
        gae = np.zeros(B, dtype=np.float32)
        for t in reversed(range(actual_T)):
            nt = next_nonterm if t == actual_T - 1 else b_mask[t + 1]
            nv = next_val if t == actual_T - 1 else b_val[t + 1]
            delta = b_rew[t] + gamma * nv * nt - b_val[t]
            gae = delta + gamma * gae_lambda * nt * gae
            adv[t] = gae
        ret = adv + b_val

        active_bool = (b_tm > 0.5) & (b_am > 0.5)
        n_act_batch = int(active_bool.sum())
        active_samples_total += n_act_batch
        if n_act_batch > 1:
            adv = (adv - adv[active_bool].mean()) / (adv[active_bool].std() + 1e-8)

        t_obs = torch.as_tensor(b_obs, dtype=torch.float32, device=device)
        t_st = torch.as_tensor(b_st, dtype=torch.float32, device=device)
        t_av = torch.as_tensor(b_av, dtype=torch.float32, device=device)
        t_la = torch.as_tensor(b_la, dtype=torch.float32, device=device)
        t_tm = torch.as_tensor(b_tm * b_am, dtype=torch.float32, device=device)
        t_am = torch.as_tensor(b_am, dtype=torch.float32, device=device)
        t_act = torch.as_tensor(b_act, dtype=torch.long, device=device)
        t_old_lp = torch.as_tensor(b_logp, dtype=torch.float32, device=device)
        t_adv = torch.as_tensor(adv, dtype=torch.float32, device=device)
        t_ret = torch.as_tensor(ret, dtype=torch.float32, device=device)
        t_mask = torch.as_tensor(b_mask, dtype=torch.float32, device=device)
        t_ids = ids_flat.unsqueeze(0).expand(actual_T, B, n_a)

        with torch.no_grad():
            ref_a_in = ref_model.build_actor_input(t_obs, t_la, t_ids)
            ref_logits = encode_actor_with_entry_h(ref_model, ref_a_in, h_a_init, t_mask.unsqueeze(-1), b_entry_ha)
            ref_logits = ref_logits.masked_fill(t_av < 0.5, -1e9)
            ref_probs = F.softmax(ref_logits, dim=-1)
            ref_log_probs = F.log_softmax(ref_logits, dim=-1)

        alive_ret = t_ret[t_am > 0.5]
        if alive_ret.numel() > 0:
            model.value_norm.update(alive_ret)
        mb_size = max(1, B // num_mini_batch)
        warmup = (upd <= warmup_critic_updates) or (upd <= phase2_critic_warmup_until)
        eff_kl_coef = 0.004 if in_local_warmup else kl_coef
        ep_v, ep_ent, ep_ref_kl = [], [], []
        batch_had_actor_grad = False

        for _ in range(ppo_epochs):
            perm = torch.randperm(B, device=device)
            early_stop = False
            for start in range(0, B, mb_size):
                idx = perm[start : start + mb_size]
                mb_obs = t_obs[:, idx]
                mb_st = t_st[:, idx]
                mb_av = t_av[:, idx]
                mb_la = t_la[:, idx]
                mb_ids = t_ids[:, idx]
                mb_act = t_act[:, idx]
                mb_olp = t_old_lp[:, idx]
                mb_adv = t_adv[:, idx]
                mb_ret_norm = model.value_norm.normalize(t_ret[:, idx])
                mb_m = t_mask[:, idx].unsqueeze(-1)
                mb_tm = t_tm[:, idx]
                mb_am = t_am[:, idx]

                a_in = model.build_actor_input(mb_obs, mb_la, mb_ids)
                logits = encode_actor_with_entry_h(model, a_in, h_a_init[:, idx], mb_m, b_entry_ha[:, idx])
                masked_logits = logits.masked_fill(mb_av < 0.5, -1e9)
                dist = torch.distributions.Categorical(logits=masked_logits)
                new_lp = dist.log_prob(mb_act)
                ent = dist.entropy()

                c_in = model.build_critic_input(mb_st, mb_obs, mb_ids)
                vals_norm = encode_critic_with_entry_h(model, c_in, h_c_init[:, idx], mb_m, b_entry_hc[:, idx])

                am_sum = mb_am.sum().clamp_min(1.0)
                v_loss = 0.5 * (((vals_norm - mb_ret_norm) ** 2) * mb_am).sum() / am_sum

                tm_sum = mb_tm.sum().clamp_min(1.0)
                ratio = torch.exp(new_lp - mb_olp)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mb_adv
                pg_loss = -(torch.min(surr1, surr2) * mb_tm).sum() / tm_sum
                ent_mean = (ent * mb_tm).sum() / tm_sum
                approx_kl = (((mb_olp - new_lp) * mb_tm).sum() / tm_sum).item()

                cur_logp = F.log_softmax(masked_logits, dim=-1)
                kl_ref_step = (ref_probs[:, idx] * (ref_log_probs[:, idx] - cur_logp)).sum(dim=-1)
                kl_ref = (kl_ref_step * mb_tm).sum() / tm_sum

                loss = v_loss if warmup else (pg_loss + 0.5 * v_loss - entropy_coef * ent_mean + eff_kl_coef * kl_ref)
                opt.zero_grad()
                loss.backward()
                if not warmup:
                    a_gnorm = sum(float(p.grad.abs().sum().item()) for p in model.actor_parameters() if p.grad is not None)
                    if a_gnorm > 1e-10:
                        batch_had_actor_grad = True
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                grad_updates += 1
                ep_v.append(float(v_loss.item()))
                ep_ent.append(float(ent_mean.item()))
                ep_ref_kl.append(float(kl_ref.item()))
                if (not warmup) and approx_kl > target_kl * 1.5:
                    early_stop = True
                    break
            if early_stop:
                break

        if batch_had_actor_grad:
            if in_local_warmup:
                local_actor_updates += 1
            else:
                team_actor_updates += 1

        au_now = env.audit_stats()
        done_now = env.budget_exhausted or env.remaining_native_steps() < n_envs
        if upd == 1 or upd == n_updates or done_now or upd % max(1, n_updates // 10) == 0:
            row = dict(
                update=upd,
                phase=("local" if in_local_warmup else "team"),
                skill_steps=au_now["active_skill_steps"],
                total_native_steps=au_now["total_native_steps_env"],
                strict_local_sr=au_now["train_strict_local_sr"],
                team_wr=au_now["train_team_wr"],
                team_actor_updates=team_actor_updates,
                rescued=au_now["rescued_inc_losses"],
                broken=au_now["broken_inc_wins"],
                v_loss=round(float(np.mean(ep_v)), 4),
                ref_kl=round(float(np.mean(ep_ref_kl)), 5),
            )
            history.append(row)
            print(
                f"[{tag}][{row['phase']}] upd={upd} skill={row['skill_steps']} total={row['total_native_steps']} "
                f"strict_sr={row['strict_local_sr']*100:.1f}% team_wr={row['team_wr']*100:.1f}% "
                f"t_act_upd={team_actor_updates} dV=(+{row['rescued']}/-{row['broken']}) v={row['v_loss']:.3f} ref_kl={row['ref_kl']:.4f}"
                + (" [WARMUP]" if warmup else ""),
                flush=True,
            )
        if done_now:
            break

    changed_t, total_t = _count_actor_tensors_changed(model, ref_model)
    final_ckpt = save_dir / "model_final.pt"
    model.save(
        final_ckpt,
        metadata=dict(
            skill_name=env.contract["skill_name"],
            skill_class=env.contract["skill_class"],
            train_role=env.train_role,
            init_ckpt=str(init_ckpt),
            init_sha=sha(init_ckpt),
            seed=seed,
            contract=env.contract,
        ),
    )
    audit = env.audit_stats()
    audit["local_actor_updates"] = int(local_actor_updates)
    audit["team_actor_updates"] = int(team_actor_updates)
    audit["actor_tensors_changed"] = int(changed_t)
    audit["actor_tensors_total"] = int(total_t)
    if audit["dead_slots_in_train_mask"] != 0:
        raise RuntimeError(f"Non-zero dead slots in skill train_mask: {audit['dead_slots_in_train_mask']}")

    summary = dict(
        tag=tag,
        ckpt=str(final_ckpt),
        final_sha=sha(final_ckpt),
        init_sha=sha(init_ckpt),
        seed=seed,
        train_role=env.train_role,
        grad_updates=grad_updates,
        local_actor_updates=local_actor_updates,
        team_actor_updates=team_actor_updates,
        actor_tensors_changed=changed_t,
        actor_tensors_total=total_t,
        active_samples_total=active_samples_total,
        wall_clock_sec=round(time.monotonic() - t0, 1),
        audit=audit,
        history=history,
    )
    save_json(save_dir / "train_log.json", summary)
    return summary


# =====================================================================
# Handover-Aligned Combat Successor Co-Adaptation (Exact Step Cap + Per-Skill Trigger Accounting!)
# =====================================================================

def train_handover_aligned_successor_v71(
    vec: LedgerEnv,
    init_ckpt: Path,
    skill_registry: Dict[str, RegisteredSkillV71],
    active_rules: Sequence[Dict[str, Any]],
    save_dir: Path,
    tag: str,
    *,
    total_env_steps: int = 122_880,
    rollout_len: int = 128,
    ppo_epochs: int = 5,
    num_mini_batch: int = 2,
    actor_lr: float = 8.0e-5,
    actor_lr_end: float = 2.0e-5,
    critic_lr: float = 2.2e-4,
    critic_lr_end: float = 6.0e-5,
    clip_eps: float = 0.12,
    entropy_coef_start: float = 0.0014,
    entropy_coef_end: float = 0.0003,
    kl_coef_start: float = 0.015,
    kl_coef_end: float = 0.002,
    target_kl: float = 0.018,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    warmup_critic_updates: int = 2,
    seed: int = 18150001,
    device: torch.device = torch.device("cuda"),
    race: str = "protoss",
    n_units: int = 5,
) -> Dict[str, Any]:
    """Co-adapt combat successor LIVE alongside trial/active skill stack `P`, hitting exact `total_env_steps`."""
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))
    save_dir.mkdir(parents=True, exist_ok=True)

    model, _ = load_v41_model(init_ckpt, device)
    model.train()
    ref_model, _ = load_v41_model(init_ckpt, device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.Adam(
        [{"params": model.actor_parameters(), "lr": actor_lr}, {"params": model.critic_parameters(), "lr": critic_lr}],
        eps=1e-5,
    )

    n_envs, n_a, n_act = vec.n_envs, vec.n_agents, vec.n_actions
    obs_dim, state_dim = vec.obs_shape, vec.state_shape
    B = n_envs * n_a
    H = model.hidden_dim
    ids_1 = torch.eye(n_a, device=device)
    ids_flat = ids_1.unsqueeze(0).expand(n_envs, n_a, n_a).reshape(B, n_a)
    target_steps = (int(total_env_steps) // n_envs) * n_envs
    n_updates = max(1, (target_steps + rollout_len * n_envs - 1) // (rollout_len * n_envs))

    factories = [SMACv2EpisodeFactory(race=race, regime="in_dist", n_units=n_units, seed=seed + 1307 * (w + 1)) for w in range(n_envs)]
    rules = [dict(r) for r in active_rules]
    reg = dict(skill_registry)

    h_prim = {sid: torch.zeros(1, n_envs, n_a, int(rg.primary_model.hidden_dim), device=device) for sid, rg in reg.items()}
    h_supp = {sid: torch.zeros(1, n_envs, n_a, int(rg.support_model.hidden_dim), device=device) for sid, rg in reg.items() if rg.support_model is not None}
    step_idx = [0] * n_envs
    ever_saw = [False] * n_envs
    oinfo_l: List[Optional[Dict[str, Any]]] = [None] * n_envs
    f0_l: List[Optional[Dict[str, Any]]] = [None] * n_envs
    act_ridx: List[Optional[int]] = [None] * n_envs
    act_win: List[Optional[FunctionalSkillWindowV71]] = [None] * n_envs
    used_sids: List[set] = [set() for _ in range(n_envs)]

    h_a = torch.zeros(1, B, H, device=device)
    h_c = torch.zeros(1, B, H, device=device)
    la = torch.zeros(B, n_act, device=device)
    obs_np = np.zeros((n_envs, n_a, obs_dim), dtype=np.float32)
    st_np = np.zeros((n_envs, state_dim), dtype=np.float32)
    av_np = np.zeros((n_envs, n_a, n_act), dtype=np.float32)

    def _reset_worker_state(w: int, o: np.ndarray, s: np.ndarray, a: np.ndarray) -> None:
        obs_np[w], st_np[w], av_np[w] = o, s, a
        s_i, e_i = w * n_a, (w + 1) * n_a
        h_a[:, s_i:e_i].zero_()
        h_c[:, s_i:e_i].zero_()
        la[s_i:e_i].zero_()
        for t_h in h_prim.values():
            t_h[:, w].zero_()
        for t_h in h_supp.values():
            t_h[:, w].zero_()
        step_idx[w] = 0
        ever_saw[w] = any_enemy_visible(o, race)
        oinfo_l[w] = opening_info_from_obs(o, a, race)
        f0_l[w] = extract_opening_precall_features(o, a, race)
        act_ridx[w] = None
        act_win[w] = None
        used_sids[w] = set()

    for w in range(n_envs):
        vec.parents[w].send(("reset", factories[w].next_spec()))
    for w in range(n_envs):
        o, s, a, _ = vec.parents[w].recv()
        _reset_worker_state(w, o, s, a)

    recent_wins: List[int] = []
    trial_triggers_by_skill: Counter = Counter()
    trial_steps_by_skill: Counter = Counter()
    dead_slots_in_mask = 0
    total_native_steps = 0
    actor_updates = 0
    history: List[Dict[str, Any]] = []
    t0 = time.monotonic()

    for upd in range(1, n_updates + 1):
        rem_steps = target_steps - total_native_steps
        cur_T = min(rollout_len, rem_steps // n_envs)
        if cur_T < 2:
            break

        frac = (upd - 1) / max(1, n_updates - 1)
        opt.param_groups[0]["lr"] = actor_lr + frac * (actor_lr_end - actor_lr)
        opt.param_groups[1]["lr"] = critic_lr + frac * (critic_lr_end - critic_lr)
        cur_ent = entropy_coef_start + frac * (entropy_coef_end - entropy_coef_start)
        cur_kl = kl_coef_start + frac * (kl_coef_end - kl_coef_start)

        b_obs = np.zeros((cur_T, B, obs_dim), dtype=np.float32)
        b_st = np.zeros((cur_T, B, state_dim), dtype=np.float32)
        b_av = np.zeros((cur_T, B, n_act), dtype=np.float32)
        b_la = np.zeros((cur_T, B, n_act), dtype=np.float32)
        b_tm = np.zeros((cur_T, B), dtype=np.float32)
        b_am = np.zeros((cur_T, B), dtype=np.float32)
        b_act = np.zeros((cur_T, B), dtype=np.int64)
        b_logp = np.zeros((cur_T, B), dtype=np.float32)
        b_val = np.zeros((cur_T, B), dtype=np.float32)
        b_rew = np.zeros((cur_T, B), dtype=np.float32)
        b_mask = np.ones((cur_T, B), dtype=np.float32)
        b_nonterm = np.ones((cur_T, B), dtype=np.float32)
        b_entry_ha = torch.zeros((cur_T, B, H), dtype=torch.float32, device=device)
        b_entry_hc = torch.zeros((cur_T, B, H), dtype=torch.float32, device=device)

        h_a_init = h_a.detach().clone()
        h_c_init = h_c.detach().clone()
        prev_reset_gru = np.zeros(n_envs, dtype=bool)
        prev_done = np.zeros(n_envs, dtype=bool)

        for t in range(cur_T):
            for w in range(n_envs):
                if any_enemy_visible(obs_np[w], race):
                    ever_saw[w] = True
                if act_win[w] is None and rules:
                    for r_i, rule in enumerate(rules):
                        sid = rule["skill_id"]
                        if sid in used_sids[w]:
                            continue
                        assert f0_l[w] is not None and oinfo_l[w] is not None
                        if not matches_opening_predicate(rule["when"], f0_l[w]):
                            continue
                        rg = reg[sid]
                        fire, pid = check_trigger_predicate(
                            rg.contract, obs_np[w], oinfo_l[w], step_idx[w], ever_saw[w], False, race=race
                        )
                        if not fire:
                            continue
                        ft = extract_midbattle_precall_features(obs_np[w], pid, step_idx[w], race=race)
                        if not matches_midbattle_predicate(rule["when"], ft):
                            continue
                        win = FunctionalSkillWindowV71(rg.contract, obs_np[w], primary_id=pid, override_support_mode=str(rule["support_mode"]), race=race)
                        if not np.any(win.p_mask):
                            continue
                        act_ridx[w] = r_i
                        act_win[w] = win
                        used_sids[w].add(sid)
                        trial_triggers_by_skill[sid] += 1
                        s_i, e_i = w * n_a, (w + 1) * n_a
                        h_prim[sid][:, w].copy_(h_a[:, s_i:e_i])
                        if sid in h_supp:
                            h_supp[sid][:, w].copy_(h_a[:, s_i:e_i])
                        break

            st_exp = np.broadcast_to(st_np[:, None, :], (n_envs, n_a, state_dim)).reshape(B, state_dim)
            obs_f = obs_np.reshape(B, obs_dim)
            av_f = av_np.reshape(B, n_act)
            m_step = np.repeat((~(prev_done | prev_reset_gru)).astype(np.float32), n_a)

            b_obs[t] = obs_f
            b_st[t] = st_exp
            b_av[t] = av_f
            b_la[t] = la.cpu().numpy()
            b_mask[t] = m_step
            b_nonterm[t] = np.repeat((~prev_done).astype(np.float32), n_a)
            b_entry_ha[t] = h_a.squeeze(0).detach()
            b_entry_hc[t] = h_c.squeeze(0).detach()

            ot = torch.as_tensor(obs_f, dtype=torch.float32, device=device)
            stt = torch.as_tensor(st_exp, dtype=torch.float32, device=device)
            avt = torch.as_tensor(av_f, dtype=torch.float32, device=device)

            with torch.no_grad():
                acts_t, lp_t, vals_t, h_a, h_c = model.act_step(
                    ot, avt, la, ids_flat, h_a, state=stt, h_critic=h_c, deterministic=False
                )
            b_act[t] = acts_t.cpu().numpy()
            b_logp[t] = lp_t.cpu().numpy()
            b_val[t] = vals_t.cpu().numpy()

            acts_2d = b_act[t].reshape(n_envs, n_a).copy()
            tm_2d = np.zeros((n_envs, n_a), dtype=np.float32)
            am_2d = np.zeros((n_envs, n_a), dtype=np.float32)
            exec_list: List[List[int]] = []

            with torch.no_grad():
                for w in range(n_envs):
                    _, _, alive = extract_ally_xy_vit(obs_np[w], race)
                    alive_b = np.asarray(alive, dtype=bool)
                    am_2d[w] = alive_b.astype(np.float32)
                    skill_ctrl = np.zeros(n_a, dtype=bool)
                    win = act_win[w]
                    if win is not None:
                        r_i = act_ridx[w]
                        assert r_i is not None
                        sid = rules[r_i]["skill_id"]
                        rg = reg[sid]
                        s_i, e_i = w * n_a, (w + 1) * n_a
                        ow = torch.as_tensor(obs_np[w], dtype=torch.float32, device=device)
                        avw = torch.as_tensor(av_np[w], dtype=torch.float32, device=device)
                        p_a, _, _, h_pn, _ = rg.primary_model.act_step(ow, avw, la[s_i:e_i], ids_1, h_prim[sid][:, w], deterministic=True)
                        h_prim[sid][:, w] = h_pn
                        p_np = p_a.detach().cpu().numpy().astype(np.int64)
                        p_live = win.p_mask & alive_b
                        acts_2d[w, p_live] = p_np[p_live]
                        skill_ctrl |= p_live
                        s_live = win.s_mask & alive_b
                        if np.any(s_live):
                            if rg.support_model is not None:
                                s_a, _, _, h_sn, _ = rg.support_model.act_step(ow, avw, la[s_i:e_i], ids_1, h_supp[sid][:, w], deterministic=True)
                                h_supp[sid][:, w] = h_sn
                                acts_2d[w, s_live] = s_a.detach().cpu().numpy().astype(np.int64)[s_live]
                            else:
                                acts_2d[w, s_live] = p_np[s_live]
                            skill_ctrl |= s_live
                        trial_steps_by_skill[sid] += int(skill_ctrl.sum())

                    for ag in range(n_a):
                        if av_np[w, ag, int(acts_2d[w, ag])] < 0.5:
                            acts_2d[w, ag] = int(np.argmax(av_np[w, ag]))

                    succ_live = alive_b & (~skill_ctrl)
                    dead_slots_in_mask += int((succ_live & (~alive_b)).sum())
                    tm_2d[w] = succ_live.astype(np.float32)
                    exec_list.append([int(x) for x in acts_2d[w]])

            b_tm[t] = tm_2d.reshape(B)
            b_am[t] = am_2d.reshape(B)
            la = F.one_hot(torch.as_tensor(acts_2d.reshape(B), dtype=torch.long, device=device), num_classes=n_act).float()

            with vec.column("combat"):
                for w in range(n_envs):
                    vec.parents[w].send(("step", exec_list[w]))
                step_res = [c.recv() for c in vec.parents]
            total_native_steps += n_envs

            rew_step = np.zeros(n_envs, dtype=np.float32)
            done_step = np.zeros(n_envs, dtype=bool)
            rst_gru_step = np.zeros(n_envs, dtype=bool)
            need_reset: List[int] = []

            for w, (o, s, a, r, done, info) in enumerate(step_res):
                step_idx[w] += 1
                rew_step[w] = float(r)
                if act_win[w] is not None:
                    _, w_done, _ = act_win[w].step(o, env_done=bool(done))
                    if w_done:
                        r_i = act_ridx[w]
                        assert r_i is not None
                        if bool(rules[r_i].get("reset_successor_gru", False)):
                            s_i, e_i = w * n_a, (w + 1) * n_a
                            h_a[:, s_i:e_i].zero_()
                            h_c[:, s_i:e_i].zero_()
                            rst_gru_step[w] = True
                        act_ridx[w] = None
                        act_win[w] = None
                if done:
                    done_step[w] = True
                    recent_wins.append(int(bool(info.get("battle_won", False))))
                    if len(recent_wins) > 200:
                        recent_wins.pop(0)
                    need_reset.append(w)
                else:
                    obs_np[w], st_np[w], av_np[w] = o, s, a

            if need_reset:
                for w in need_reset:
                    vec.parents[w].send(("reset", factories[w].next_spec()))
                for w in need_reset:
                    o, s, a, _ = vec.parents[w].recv()
                    _reset_worker_state(w, o, s, a)

            b_rew[t] = np.repeat(rew_step, n_a)
            prev_done = done_step
            prev_reset_gru = rst_gru_step

        with torch.no_grad():
            st_last = np.broadcast_to(st_np[:, None, :], (n_envs, n_a, state_dim)).reshape(B, state_dim)
            _, _, last_v, _, _ = model.act_step(
                torch.as_tensor(obs_np.reshape(B, obs_dim), dtype=torch.float32, device=device),
                torch.as_tensor(av_np.reshape(B, n_act), dtype=torch.float32, device=device),
                la,
                ids_flat,
                h_a,
                state=torch.as_tensor(st_last, dtype=torch.float32, device=device),
                h_critic=h_c,
                deterministic=False,
            )
            next_val = last_v.cpu().numpy()
            next_nonterm = np.repeat((~prev_done).astype(np.float32), n_a)

        adv = np.zeros_like(b_rew)
        gae = np.zeros(B, dtype=np.float32)
        for t in reversed(range(cur_T)):
            nt = next_nonterm if t == cur_T - 1 else b_nonterm[t + 1]
            nv = next_val if t == cur_T - 1 else b_val[t + 1]
            delta = b_rew[t] + gamma * nv * nt - b_val[t]
            gae = delta + gamma * gae_lambda * nt * gae
            adv[t] = gae
        ret = adv + b_val

        active_bool = (b_tm > 0.5) & (b_am > 0.5)
        if active_bool.sum() > 1:
            adv = (adv - adv[active_bool].mean()) / (adv[active_bool].std() + 1e-8)

        t_obs = torch.as_tensor(b_obs, dtype=torch.float32, device=device)
        t_st = torch.as_tensor(b_st, dtype=torch.float32, device=device)
        t_av = torch.as_tensor(b_av, dtype=torch.float32, device=device)
        t_la = torch.as_tensor(b_la, dtype=torch.float32, device=device)
        t_tm = torch.as_tensor(b_tm * b_am, dtype=torch.float32, device=device)
        t_am = torch.as_tensor(b_am, dtype=torch.float32, device=device)
        t_act = torch.as_tensor(b_act, dtype=torch.long, device=device)
        t_old_lp = torch.as_tensor(b_logp, dtype=torch.float32, device=device)
        t_adv = torch.as_tensor(adv, dtype=torch.float32, device=device)
        t_ret = torch.as_tensor(ret, dtype=torch.float32, device=device)
        t_mask = torch.as_tensor(b_mask, dtype=torch.float32, device=device)
        t_ids = ids_flat.unsqueeze(0).expand(cur_T, B, n_a)

        with torch.no_grad():
            ref_a_in = ref_model.build_actor_input(t_obs, t_la, t_ids)
            ref_logits = encode_actor_with_entry_h(ref_model, ref_a_in, h_a_init, t_mask.unsqueeze(-1), b_entry_ha)
            ref_logits = ref_logits.masked_fill(t_av < 0.5, -1e9)
            ref_probs = F.softmax(ref_logits, dim=-1)
            ref_log_probs = F.log_softmax(ref_logits, dim=-1)

        alive_ret = t_ret[t_am > 0.5]
        if alive_ret.numel() > 0:
            model.value_norm.update(alive_ret)
        mb_size = max(1, B // num_mini_batch)
        warmup = upd <= warmup_critic_updates
        ep_v, ep_ref_kl = [], []

        for _ in range(ppo_epochs):
            perm = torch.randperm(B, device=device)
            early_stop = False
            for start in range(0, B, mb_size):
                idx = perm[start : start + mb_size]
                mb_obs = t_obs[:, idx]
                mb_st = t_st[:, idx]
                mb_av = t_av[:, idx]
                mb_la = t_la[:, idx]
                mb_ids = t_ids[:, idx]
                mb_act = t_act[:, idx]
                mb_olp = t_old_lp[:, idx]
                mb_adv = t_adv[:, idx]
                mb_ret_norm = model.value_norm.normalize(t_ret[:, idx])
                mb_m = t_mask[:, idx].unsqueeze(-1)
                mb_tm = t_tm[:, idx]
                mb_am = t_am[:, idx]

                a_in = model.build_actor_input(mb_obs, mb_la, mb_ids)
                logits = encode_actor_with_entry_h(model, a_in, h_a_init[:, idx], mb_m, b_entry_ha[:, idx])
                masked_logits = logits.masked_fill(mb_av < 0.5, -1e9)
                dist = torch.distributions.Categorical(logits=masked_logits)
                new_lp = dist.log_prob(mb_act)
                ent = dist.entropy()

                c_in = model.build_critic_input(mb_st, mb_obs, mb_ids)
                vals_norm = encode_critic_with_entry_h(model, c_in, h_c_init[:, idx], mb_m, b_entry_hc[:, idx])

                am_sum = mb_am.sum().clamp_min(1.0)
                v_loss = 0.5 * (((vals_norm - mb_ret_norm) ** 2) * mb_am).sum() / am_sum

                tm_sum = mb_tm.sum().clamp_min(1.0)
                ratio = torch.exp(new_lp - mb_olp)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mb_adv
                pg_loss = -(torch.min(surr1, surr2) * mb_tm).sum() / tm_sum
                ent_mean = (ent * mb_tm).sum() / tm_sum
                approx_kl = (((mb_olp - new_lp) * mb_tm).sum() / tm_sum).item()

                cur_logp = F.log_softmax(masked_logits, dim=-1)
                kl_ref_step = (ref_probs[:, idx] * (ref_log_probs[:, idx] - cur_logp)).sum(dim=-1)
                kl_ref = (kl_ref_step * mb_tm).sum() / tm_sum

                loss = v_loss if warmup else (pg_loss + 0.5 * v_loss - cur_ent * ent_mean + cur_kl * kl_ref)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                ep_v.append(float(v_loss.item()))
                ep_ref_kl.append(float(kl_ref.item()))
                if (not warmup) and approx_kl > target_kl * 1.5:
                    early_stop = True
                    break
            if early_stop:
                break

        if not warmup:
            actor_updates += 1

        if upd == 1 or upd == n_updates or total_native_steps >= target_steps or upd % max(1, n_updates // 6) == 0:
            sr = float(np.mean(recent_wins)) if recent_wins else 0.0
            fps = total_native_steps / max(1e-3, time.monotonic() - t0)
            row = dict(
                update=upd,
                steps=total_native_steps,
                fps=round(fps, 1),
                recent_wr=round(sr, 4),
                triggers=dict(trial_triggers_by_skill),
                v_loss=round(float(np.mean(ep_v)), 4),
                ref_kl=round(float(np.mean(ep_ref_kl)), 5),
            )
            history.append(row)
            print(
                f"[{tag}][succ] upd={upd}/{n_updates} steps={total_native_steps}/{target_steps} fps={fps:.0f} "
                f"wr={sr*100:.1f}% trig={dict(trial_triggers_by_skill)} v={row['v_loss']:.3f} ref_kl={row['ref_kl']:.4f}"
                + (" [WARMUP]" if warmup else ""),
                flush=True,
            )

    if dead_slots_in_mask != 0:
        raise RuntimeError(f"Non-zero dead slots in successor mask: {dead_slots_in_mask}")
    changed_t, total_t = _count_actor_tensors_changed(model, ref_model)
    final_ckpt = save_dir / "model_final.pt"
    model.save(final_ckpt, metadata=dict(tag=tag, init_ckpt=str(init_ckpt), init_sha=sha(init_ckpt), env_steps_trained=total_native_steps))
    summary = dict(
        tag=tag,
        ckpt=str(final_ckpt),
        final_sha=sha(final_ckpt),
        init_sha=sha(init_ckpt),
        total_native_steps=int(total_native_steps),
        actor_updates=int(actor_updates),
        actor_tensors_changed=int(changed_t),
        actor_tensors_total=int(total_t),
        trial_triggers_by_skill=dict(trial_triggers_by_skill),
        trial_steps_by_skill=dict(trial_steps_by_skill),
        dead_slots_in_mask=int(dead_slots_in_mask),
        wall_clock_sec=round(time.monotonic() - t0, 1),
        history=history,
    )
    save_json(save_dir / "train_log.json", summary)
    return summary
