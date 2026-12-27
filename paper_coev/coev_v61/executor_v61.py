"""Zero-API Hierarchical Multi-Skill Runtime V6.1 with Exact Warm History Inheritance.

Fixes `20261216_v6_audit` §4.2–4.3:
  - `history_mode="inherit"` (default): upon mid-battle skill entry, the skill inherits the
    backbone's exact live GRU hidden state `h_base[:, w]` and true `last_act[w]`, guaranteeing
    0/N action divergence when skill weights equal backbone weights.
  - `history_mode="zero"`: retained ONLY as an explicit P0 diagnostic control to quantify cold-GRU
    handover shock on real SC2 episodes.
  - Uses `FunctionalSkillWindowV61` (alive-intersected masks & fixed-entry-denominator team HP drop).
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from paper_coev.coev_v61.contracts_v61 import (
    FunctionalSkillWindowV61,
    any_enemy_visible,
    check_trigger_predicate,
    opening_info_from_obs,
    opening_matches_scope,
    validate_contract_semantics,
)


class SkillSlotV61:
    """One active entry in a frozen V6.1 Team Skill Plan."""

    def __init__(
        self,
        slot_id: str,
        contract: Dict[str, Any],
        primary_model: torch.nn.Module,
        enabled_scopes: Sequence[str],
        *,
        support_model: Optional[torch.nn.Module] = None,
        override_support_mode: Optional[str] = None,
        priority: int = 0,
    ):
        validate_contract_semantics(contract)
        self.slot_id = str(slot_id)
        self.contract = dict(contract)
        self.primary_model = primary_model.eval()
        self.support_model = support_model.eval() if support_model is not None else None
        self.enabled_scopes = list(enabled_scopes)
        self.override_support_mode = override_support_mode
        self.priority = int(priority)

    def scope_allows(self, opening_info: Dict[str, Any]) -> bool:
        return any(opening_matches_scope(opening_info, sc) for sc in self.enabled_scopes)


class FunctionalSkillCoordinatorV61:
    """Deterministic V6.1 multi-skill runtime with exact warm GRU & last-action inheritance."""

    def __init__(
        self,
        backbone_model: torch.nn.Module,
        skill_slots: Sequence[SkillSlotV61],
        n_envs: int,
        device: torch.device = torch.device("cpu"),
        race: str = "protoss",
        history_mode: str = "inherit",
    ):
        if history_mode not in ("inherit", "zero"):
            raise ValueError(f"history_mode must be 'inherit' or 'zero', got {history_mode}")
        self.backbone = backbone_model.eval()
        self.history_mode = history_mode
        order = {"opening_pre": 0, "role_specialist": 1, "cross_role_parallel": 2, "phased_handover": 3}
        self.slots: List[SkillSlotV61] = sorted(
            list(skill_slots),
            key=lambda s: (order[s.contract["skill_class"]], s.priority, s.slot_id),
        )
        self.n_envs = int(n_envs)
        self.device = device
        self.race = race
        self.n_agents = 5
        self.n_actions = 11
        self._init_buffers(5, 11)
        self.ep_state: List[Optional[Dict[str, Any]]] = [None] * self.n_envs

    def _init_buffers(self, n_a: int, n_act: int) -> None:
        self.n_agents = int(n_a)
        self.n_actions = int(n_act)
        self.h_base = torch.zeros(1, self.n_envs, n_a, self.backbone.hidden_dim, device=self.device)
        self.h_prim: Dict[str, torch.Tensor] = {
            s.slot_id: torch.zeros(1, self.n_envs, n_a, s.primary_model.hidden_dim, device=self.device)
            for s in self.slots
        }
        self.h_supp: Dict[str, torch.Tensor] = {
            s.slot_id: torch.zeros(1, self.n_envs, n_a, s.support_model.hidden_dim, device=self.device)
            for s in self.slots
            if s.support_model is not None
        }
        self.last_act = torch.zeros(self.n_envs, n_a, n_act, device=self.device)
        self.ids = torch.eye(n_a, device=self.device)

    def reset_envs(self, env_indices: Sequence[int], obs_batch: np.ndarray, avail_batch: np.ndarray) -> None:
        n_a, n_act = int(obs_batch.shape[-2]), int(avail_batch.shape[-1])
        if (n_a, n_act) != (self.n_agents, self.n_actions):
            self._init_buffers(n_a, n_act)
        for b_i, w in enumerate(env_indices):
            self.h_base[:, w].zero_()
            for t in self.h_prim.values():
                t[:, w].zero_()
            for t in self.h_supp.values():
                t[:, w].zero_()
            self.last_act[w].zero_()
            oinfo = opening_info_from_obs(obs_batch[b_i], avail_batch[b_i], self.race)
            self.ep_state[w] = dict(
                opening_info=oinfo,
                step=0,
                ever_saw_enemy=any_enemy_visible(obs_batch[b_i], self.race),
                active_slot=None,
                active_window=None,
                used_slots=set(),
                history=[],
                act_hasher=hashlib.sha256(),
            )

    def _maybe_enter_skill(self, w: int, obs: np.ndarray) -> None:
        st = self.ep_state[w]
        assert st is not None
        if st["active_slot"] is not None:
            return
        oinfo = st["opening_info"]
        for slot in self.slots:
            if not slot.scope_allows(oinfo):
                continue
            fire, pid = check_trigger_predicate(
                slot.contract,
                obs,
                oinfo,
                step_idx=int(st["step"]),
                ever_saw_enemy=bool(st["ever_saw_enemy"]),
                already_used_this_ep=(slot.slot_id in st["used_slots"]),
                race=self.race,
            )
            if fire:
                win = FunctionalSkillWindowV61(
                    slot.contract,
                    obs,
                    primary_id=pid,
                    override_support_mode=slot.override_support_mode,
                    race=self.race,
                )
                if not np.any(win.p_mask):
                    continue
                # FIX §4.2: Exact warm GRU inheritance vs explicit cold-zero diagnostic mode
                if self.history_mode == "inherit" and slot.primary_model.hidden_dim == self.backbone.hidden_dim:
                    self.h_prim[slot.slot_id][:, w].copy_(self.h_base[:, w])
                else:
                    self.h_prim[slot.slot_id][:, w].zero_()
                if slot.slot_id in self.h_supp:
                    if self.history_mode == "inherit" and slot.support_model is not None and slot.support_model.hidden_dim == self.backbone.hidden_dim:
                        self.h_supp[slot.slot_id][:, w].copy_(self.h_base[:, w])
                    else:
                        self.h_supp[slot.slot_id][:, w].zero_()
                st["active_slot"] = slot
                st["active_window"] = win
                st["used_slots"].add(slot.slot_id)
                st["enter_step"] = int(st["step"])
                return

    def _finish_active_window(self, w: int, info: Dict[str, Any]) -> None:
        st = self.ep_state[w]
        assert st is not None
        slot: SkillSlotV61 = st["active_slot"]
        win: FunctionalSkillWindowV61 = st["active_window"]
        st["history"].append(
            dict(
                slot_id=slot.slot_id,
                skill_class=slot.contract["skill_class"],
                support_mode=win.support_mode,
                enter_step=int(st["enter_step"]),
                exit_step=int(st["step"]),
                duration=int(info["t"]),
                exit_reason=str(info["exit_reason"]),
                local_success=bool(info["local_success"]),
                primary_agent_steps=int(info["primary_agent_steps"]),
                support_person_steps=int(info["support_person_steps"]),
                allies_lost_in_window=int(info["allies_lost_in_window"]),
                team_hp_drop=float(info["team_hp_drop"]),
                cum_tracked_enemy_dmg=float(info["cum_tracked_enemy_dmg"]),
                unknown_disappear_events=int(info["unknown_disappear_events"]),
            )
        )
        if bool(slot.contract["handover"]["reset_successor_gru"]):
            self.h_base[:, w].zero_()
        st["active_slot"] = None
        st["active_window"] = None

    @torch.no_grad()
    def act(
        self,
        obs_batch: np.ndarray,
        avail_batch: np.ndarray,
        env_indices: Sequence[int],
        deterministic: bool = True,
    ) -> np.ndarray:
        acts_out = np.zeros((len(env_indices), self.n_agents), dtype=np.int64)
        for b_i, w in enumerate(env_indices):
            st = self.ep_state[w]
            assert st is not None
            obs = obs_batch[b_i]
            av = avail_batch[b_i]

            if any_enemy_visible(obs, self.race):
                st["ever_saw_enemy"] = True

            if st["step"] > 0 and st["active_window"] is not None:
                _, w_done, w_info = st["active_window"].step(obs, env_done=False)
                if w_done:
                    self._finish_active_window(w, w_info)

            self._maybe_enter_skill(w, obs)

            ot = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            avt = torch.as_tensor(av, dtype=torch.float32, device=self.device)
            la = self.last_act[w]

            base_acts_t, _, _, h_bn, _ = self.backbone.act_step(
                ot, avt, la, self.ids, self.h_base[:, w], deterministic=deterministic
            )
            self.h_base[:, w] = h_bn
            chosen = base_acts_t.detach().cpu().numpy().astype(np.int64)

            if st["active_slot"] is not None:
                slot: SkillSlotV61 = st["active_slot"]
                win: FunctionalSkillWindowV61 = st["active_window"]
                p_acts_t, _, _, h_pn, _ = slot.primary_model.act_step(
                    ot, avt, la, self.ids, self.h_prim[slot.slot_id][:, w], deterministic=deterministic
                )
                self.h_prim[slot.slot_id][:, w] = h_pn
                p_acts = p_acts_t.detach().cpu().numpy().astype(np.int64)
                chosen[win.p_mask] = p_acts[win.p_mask]

                if np.any(win.s_mask):
                    if slot.support_model is not None:
                        s_acts_t, _, _, h_sn, _ = slot.support_model.act_step(
                            ot, avt, la, self.ids, self.h_supp[slot.slot_id][:, w], deterministic=deterministic
                        )
                        self.h_supp[slot.slot_id][:, w] = h_sn
                        s_acts = s_acts_t.detach().cpu().numpy().astype(np.int64)
                        chosen[win.s_mask] = s_acts[win.s_mask]
                    else:
                        chosen[win.s_mask] = p_acts[win.s_mask]

            acts_out[b_i] = chosen
            self.last_act[w] = F.one_hot(torch.as_tensor(chosen, dtype=torch.long, device=self.device), num_classes=self.n_actions).float()
            st["act_hasher"].update(chosen.tobytes())
            st["step"] += 1
        return acts_out

    def on_terminal(self, env_idx: int, obs: np.ndarray, avail: Optional[np.ndarray] = None) -> None:
        st = self.ep_state[env_idx]
        if st is not None and st["active_window"] is not None:
            _, _, w_info = st["active_window"].step(obs, env_done=True)
            self._finish_active_window(env_idx, w_info)

    def get_env_telemetry(self, env_idx: int) -> Dict[str, Any]:
        st = self.ep_state[env_idx]
        if st is None:
            return {}
        hist = list(st["history"])
        return dict(
            opening_cell=str(st["opening_info"]["cell"]),
            opening_has_rare=bool(st["opening_info"]["has_rare"]),
            history_mode=self.history_mode,
            skills_triggered=[h["slot_id"] for h in hist],
            skill_events=hist,
            total_primary_agent_steps=sum(h["primary_agent_steps"] for h in hist),
            total_support_person_steps=sum(h["support_person_steps"] for h in hist),
            any_skill_triggered=bool(len(hist) > 0),
            actions_sha256=st["act_hasher"].hexdigest()[:16],
        )
