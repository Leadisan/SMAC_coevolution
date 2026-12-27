"""Two-Wave Sequential Attrition SMACv2 Environment (`10gen_protoss`, zero scripted skill unlocks).

Exogenous physical mechanics (100% identical across all baselines & arms):
  - At t=0, allies spawn alongside Enemy Wave 1 (`e_0 .. e_{w1-1}`).
  - Enemy Wave 2 (`e_{w1} .. e_4`) warps in via native SC2 `DebugCreateUnit` at the exact step when
    EITHER Wave 1 is cleared (`w1_alive == 0`) OR exogenous timer `t >= deadline` is reached,
    preserving 100% real ally positions, surviving units, remaining HP, shields, and weapon cooldowns.
"""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
import numpy as np
from s2clientprotocol import common_pb2 as sc_common
from s2clientprotocol import debug_pb2 as d_pb
from smacv2.env.starcraft2.starcraft2 import CannotResetException, protocol

from paper_coev.config import UNIT_ATTRIBUTES
from paper_coev.smac_p7.local_obs import LocalObs


def _make_pending_unit(unit_type_id: int, x: float, y: float):
    return SimpleNamespace(
        tag=0,
        unit_type=int(unit_type_id),
        owner=2,
        pos=SimpleNamespace(x=float(x), y=float(y)),
        health=0.0,
        health_max=1.0,
        shield=0.0,
        shield_max=1.0,
        energy=0.0,
        weapon_cooldown=0.0,
    )


class TwoWaveObs(LocalObs):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._tw_enabled = False
        self._w1_count = self.n_enemies
        self._w2_deadline = 9999
        self._wave2_spawned = True
        self._wave2_tick = 0
        self._pending_specs = []

    def _compute_exact_max_reward(self, enemy_team):
        attrs = UNIT_ATTRIBUTES.get("protoss", {})
        hp_sum = sum(float(attrs[u]["hp"] + attrs[u]["shield"]) for u in enemy_team)
        return float(len(enemy_team) * self.reward_death_value + self.reward_win + hp_sum)

    def init_units(self, ally_team, enemy_team, episode_config={}):
        tw = episode_config.get("wave2")
        if not tw:
            self._tw_enabled = False
            self._w1_count = self.n_enemies
            self._wave2_spawned = True
            self._wave2_tick = 0
            self._pending_specs = []
            return super().init_units(ally_team, enemy_team, episode_config=episode_config)

        self._tw_enabled = True
        w1 = int(tw["wave1_count"])
        self._w1_count = w1
        self._w2_deadline = int(tw["deadline"])
        self._wave2_spawned = False
        self._wave2_tick = -1

        self._init_ally_unit_types(0)
        self.max_reward = self._compute_exact_max_reward(enemy_team)

        # Spawn all 5 allies, and ONLY Wave-1 enemies (0 .. w1-1)
        self._create_new_team(ally_team, episode_config, ally=True)
        w1_cmds = []
        for idx in range(w1):
            ut = self._convert_unit_name_to_unit_type(enemy_team[idx], ally=False)
            p = self.enemy_start_positions[idx]
            w1_cmds.append(
                d_pb.DebugCommand(
                    create_unit=d_pb.DebugCreateUnit(
                        unit_type=ut,
                        owner=2,
                        pos=sc_common.Point2D(x=float(p[0]), y=float(p[1])),
                        quantity=1,
                    )
                )
            )
        self._controller.debug(w1_cmds)
        self._pending_specs = [
            (
                idx,
                self._convert_unit_name_to_unit_type(enemy_team[idx], ally=False),
                float(self.enemy_start_positions[idx][0]),
                float(self.enemy_start_positions[idx][1]),
            )
            for idx in range(w1, self.n_enemies)
        ]

        try:
            self._controller.step(1)
            self._obs = self._controller.observe()
        except (protocol.ProtocolError, protocol.ConnectionError):
            self.full_restart()
            return self.reset(episode_config=episode_config)

        for _ in range(1000):
            ally_units = [u for u in self._obs.observation.raw_data.units if u.owner == 1]
            enemy_units = [u for u in self._obs.observation.raw_data.units if u.owner == 2]
            if len(ally_units) == self.n_agents and len(enemy_units) == w1:
                ally_sorted = sorted(ally_units, key=lambda u: (u.unit_type, u.pos.x, u.pos.y))
                self.agents = {i: u for i, u in enumerate(ally_sorted)}
                # Deterministically assign Wave-1 enemies to slots 0..w1-1 by nearest spawn position
                rem = list(enemy_units)
                self.enemies = {}
                for idx in range(w1):
                    tx, ty = float(self.enemy_start_positions[idx][0]), float(self.enemy_start_positions[idx][1])
                    best = min(rem, key=lambda u: (u.pos.x - tx) ** 2 + (u.pos.y - ty) ** 2)
                    rem.remove(best)
                    self.enemies[idx] = best
                for idx, ut, px, py in self._pending_specs:
                    self.enemies[idx] = _make_pending_unit(ut, px, py)
                    self.death_tracker_enemy[idx] = 1
                self._unit_types = [u.unit_type for u in ally_sorted] + [
                    self.enemies[i].unit_type for i in range(self.n_enemies)
                ]
                return
            try:
                self._controller.step(1)
                self._obs = self._controller.observe()
            except (protocol.ProtocolError, protocol.ConnectionError):
                self.full_restart()
                return self.reset(episode_config=episode_config)
        raise CannotResetException("TwoWaveObs: failed to spawn Wave-1 units")

    def _warp_in_wave2(self):
        existing_tags = {self.enemies[i].tag for i in range(self._w1_count) if self.enemies[i].tag}
        # Optionally center Wave-2 arrival relative to current surviving ally centroid if dynamic_anchor is set
        cmds = []
        target_coords = []
        for idx, ut, px, py in self._pending_specs:
            cmds.append(
                d_pb.DebugCommand(
                    create_unit=d_pb.DebugCreateUnit(
                        unit_type=ut,
                        owner=2,
                        pos=sc_common.Point2D(x=px, y=py),
                        quantity=1,
                    )
                )
            )
            target_coords.append((idx, ut, px, py))
        self._controller.debug(cmds)
        for _ in range(50):
            self._controller.step(1)
            self._obs = self._controller.observe()
            new_e = [
                u for u in self._obs.observation.raw_data.units
                if u.owner == 2 and u.tag not in existing_tags and u.health > 0
            ]
            if len(new_e) >= len(target_coords):
                rem = list(new_e)
                for idx, _ut, tx, ty in target_coords:
                    best = min(rem, key=lambda u: (u.pos.x - tx) ** 2 + (u.pos.y - ty) ** 2)
                    rem.remove(best)
                    self.enemies[idx] = best
                    if self.previous_enemy_units is not None:
                        self.previous_enemy_units[idx] = deepcopy(best)
                    self.death_tracker_enemy[idx] = 0
                    self.enemy_tags[idx] = None
                    self.obs_enemies[idx, :] = 0
                # Refresh alive ally pointers after the 1-tick warp-in observe
                for al_id, al_u in self.agents.items():
                    for u in self._obs.observation.raw_data.units:
                        if u.tag == al_u.tag:
                            self.agents[al_id] = u
                            break
                self._wave2_spawned = True
                self._wave2_tick = int(self._episode_steps)
                return
        raise RuntimeError("TwoWaveObs: Wave-2 units failed to warp in")

    def step(self, actions):
        if not self._tw_enabled or self._wave2_spawned:
            rew, term, info = super().step(actions)
            if self._tw_enabled and isinstance(info, dict):
                info["wave2_spawned"] = 1
                info["wave2_tick"] = int(self._wave2_tick)
            return rew, term, info

        # Wave 2 has not yet warped in: run one normal SC2 step on Wave 1
        actions_int = [int(a) for a in actions]
        self.last_action = np.eye(self.n_actions)[np.array(actions_int)]
        sc_actions = []
        for a_id, action in enumerate(actions_int):
            sc_action = self.get_agent_action(a_id, action)
            if sc_action:
                sc_actions.append(sc_action)
        from s2clientprotocol import sc2api_pb2 as sc_pb
        try:
            self._controller.actions(sc_pb.RequestAction(actions=sc_actions))
            self._controller.step(self._step_mul)
            self._obs = self._controller.observe()
        except (protocol.ProtocolError, protocol.ConnectionError):
            self.full_restart()
            return 0, True, {}

        self._total_steps += 1
        self._episode_steps += 1

        game_end_code = self.update_units()
        reward = self.reward_battle()
        info = {"battle_won": False}

        n_ally_alive = sum(1 for u in self.agents.values() if u.health > 0)
        w1_alive = sum(1 for eid in range(self._w1_count) if self.enemies[eid].health > 0)

        # Suppress premature victory if Wave 1 died while Wave 2 is still pending!
        if n_ally_alive > 0 and (w1_alive == 0 or self._episode_steps >= self._w2_deadline):
            self._warp_in_wave2()
            game_end_code = None
        elif n_ally_alive > 0 and game_end_code == 1:
            game_end_code = None

        dead_allies = 0
        for _al_id, al_unit in self.agents.items():
            if al_unit.health == 0:
                dead_allies += 1
                for e in range(self.n_enemies):
                    if self.enemy_tags[e] == _al_id:
                        self.enemy_tags[e] = None
                        self.obs_enemies[e, :] = 0
                        self.obs_enemies[:, _al_id] = 0
        spawned_cnt = self.n_enemies if self._wave2_spawned else self._w1_count
        dead_enemies = 0
        for _e_id in range(spawned_cnt):
            if self.enemies[_e_id].health == 0:
                dead_enemies += 1
                self.enemy_tags[_e_id] = None
                self.obs_enemies[_e_id, :] = 0

        info["dead_allies"] = dead_allies
        info["dead_enemies"] = dead_enemies
        info["wave2_spawned"] = int(self._wave2_spawned)
        info["wave2_tick"] = int(self._wave2_tick)

        terminated = False
        if game_end_code == -1 and not self.defeat_counted:
            terminated = True
            self.battles_game += 1
            self.defeat_counted = True
            reward = (reward + self.reward_defeat) if not self.reward_sparse else -1
        elif self._episode_steps >= self.episode_limit:
            terminated = True
            self.battles_game += 1
            self.timeouts += 1

        if terminated:
            self._episode_count += 1
        if self.reward_scale:
            reward /= self.max_reward / self.reward_scale_rate
        self.reward = reward
        return reward, terminated, info
