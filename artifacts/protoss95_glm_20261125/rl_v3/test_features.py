"""Feature parity and timeline tests. Run with python -m unittest rl_v3.test_features."""
from copy import deepcopy
import unittest

import numpy as np

from .features import FeatureBuilder, OUTCOME_FIELDS, SUMMARY_FIELDS


def trace_row(step):
    allies = {"u0": [74, [7., 8.], 80., 80., 0.], "u1": [73, [6., 7.], 100., 50., 5.]}
    enemies = {"e3": [73, [8., 8.], 100., 50., None]}
    masks = [[0, 1, 1, 1, 1, 1, 0, 0, 0, 1, 0] for _ in allies]
    masks += [[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] for _ in range(3)]
    return {"step": step, "allies": allies, "visible_enemies": enemies, "masks": masks}


def payload_from(row):
    def unit(name, raw):
        return {"unit_type_id": raw[0], "position": raw[1], "health": raw[2],
                "shield": raw[3], "weapon_cooldown_loops": raw[4], "tag": name, "alive": True}
    allies = {name: unit(name, raw) for name, raw in row["allies"].items()}
    foes = {name: unit(name, raw) for name, raw in row["visible_enemies"].items()}
    for i in range(5):
        allies.setdefault(f"u{i}", {"alive": False})
    movement, relations = {}, {}
    for i, mask in enumerate(row["masks"]):
        if mask[0]:
            continue
        movement[f"u{i}"] = {str(k): {} for k in range(2, 6) if mask[k]}
        relations[f"u{i}"] = {e: {"smac_attack_available": mask[6 + int(e[1:])]} for e in foes}
    return {"state": {"episode": 1, "steps_remaining": 201 - row["step"],
                      "allies": allies, "visible_enemies": foes, "movement_candidates": movement,
                      "relations": relations}}


BASE = [9, 1, 0, 0, 0]
EXECUTED = [4, 1, 0, 0, 0]


class FeatureTests(unittest.TestCase):
    def test_target_and_protected_bindings(self):
        row = trace_row(1)
        targets = [1, 0, 0, 1, 0]  # e0 is hidden, e3 is visible
        state = FeatureBuilder().build(row, BASE, [1, 2, 0, 0, 0], targets, [0, 1, 1, 0, 0])
        np.testing.assert_array_equal(state['roles'], [1, 2, 0, 0, 0])
        np.testing.assert_array_equal(state['protected_mask'], [0, 1, 0, 0, 0])
        np.testing.assert_array_equal(state['enemy_roles'], [0, 0, 0, 1, 0])
        other = FeatureBuilder().build(row, BASE, [0, 1, 0, 0, 0], protected_mask=[1, 0, 0, 0, 0])
        self.assertEqual(other['roles'][0], 3)
        direct = FeatureBuilder().build(row, BASE, [3, 1, 0, 0, 0])
        np.testing.assert_array_equal(other['protected_mask'], direct['protected_mask'])
        plain = FeatureBuilder().build(row, BASE)
        self.assertFalse(plain['protected_mask'].any())
        self.assertFalse(plain['enemy_roles'].any())
        with self.assertRaises(ValueError):
            FeatureBuilder().build(row, BASE, enemy_roles=[0, 0, 0, 2, 0])
        with self.assertRaises(ValueError):
            FeatureBuilder().build(row, BASE, protected_mask=[1, 0])

    def test_live_and_trace_share_history_and_hide_privileged_values(self):
        online, offline = FeatureBuilder(), FeatureBuilder()
        for beat in range(1, 4):
            row = trace_row(beat)
            row["allies"]["u0"][1][0] += beat / 2
            row["allies"]["u0"][3] -= beat
            row["allies"]["u0"][4] += beat * 2
            state = payload_from(row)
            state["state"]["enemies"] = {"e2": {"health": 80}}
            state["state"]["visible_enemies"]["e3"].update(orders=["hidden"], weapon_cooldown_loops=50)
            row["tactic"] = {"hidden_target": "u3"}
            wrapped = {"payload": state, "base_action": BASE, "exec_action": EXECUTED}
            observed, archived = online.build(wrapped, BASE), offline.build(row, BASE)
            for key in observed:
                np.testing.assert_array_equal(archived[key], observed[key], err_msg=key)
            self.assertEqual(bool(observed["reset"][0]), beat == 1)
            if beat > 1:
                self.assertEqual(observed["prev_base_action"][0], 9)
                self.assertEqual(observed["prev_exec_action"][0], 4)
                self.assertEqual(observed["summary"][0, SUMMARY_FIELDS.index("prev_exec_east")], 1.)
                self.assertAlmostEqual(observed["outcomes"][0, OUTCOME_FIELDS.index("shield_delta")], -1/80)
                self.assertEqual(observed["outcomes"][0, OUTCOME_FIELDS.index("dx")], .25)
                self.assertEqual(observed["outcomes"][0, OUTCOME_FIELDS.index("cooldown_reset_observed")], 1.)
            online.commit(EXECUTED)
            offline.commit(EXECUTED)

    def test_death_visibility_break_and_new_episode(self):
        builder = FeatureBuilder()
        row = trace_row(1)
        builder.build(row, BASE)
        builder.commit(EXECUTED)
        dead = trace_row(2)
        del dead["allies"]["u0"]
        dead["masks"][0] = dead["masks"][2].copy()
        dead["visible_enemies"] = {}
        dead["masks"][1][9] = 0
        result = builder.build(dead, [0, 1, 0, 0, 0])
        self.assertTrue(result["reset"][0])
        self.assertFalse(result["alive"][0])
        self.assertEqual(result["outcomes"][0, OUTCOME_FIELDS.index("died")], 1.)
        self.assertEqual(result["outcomes"][0, OUTCOME_FIELDS.index("hp_delta")], -1.)
        self.assertEqual(result["prev_base_action"][0], 9)
        self.assertEqual(result["prev_exec_action"][0], 4)
        self.assertFalse(result["summary"][0].any())
        builder.commit([0, 1, 0, 0, 0])
        new = builder.build(trace_row(3), BASE)
        self.assertTrue(new["reset"][0])
        self.assertEqual(new["enemies"][3, 7], 0.)
        self.assertFalse(new["outcomes"][0].any())
        builder.commit(BASE)
        self.assertTrue(builder.build(row, BASE)["reset"].all())

    def test_tag_replacement_and_commits(self):
        builder = FeatureBuilder()
        base = builder.build(payload_from(trace_row(1)), BASE)
        with self.assertRaises(RuntimeError):
            builder.build(trace_row(2), BASE)
        with self.assertRaises(ValueError):
            builder.commit([8, 1, 0, 0, 0])
        builder.commit(EXECUTED)
        state = payload_from(trace_row(2))
        state["state"]["allies"]["u0"]["tag"] = "new-unit-tag"
        second = builder.build(state, BASE)
        self.assertTrue(second["reset"][0])
        self.assertFalse(second["outcomes"][0].any())
        self.assertFalse(second["reset"][1])
        builder.reset()
        with self.assertRaises(RuntimeError):
            builder.commit(BASE)
        # The current teacher label may change without changing the BC model inputs.
        alt = builder.build(deepcopy(payload_from(trace_row(1))), EXECUTED)
        for key in ("allies", "enemies", "summary", "global"):
            np.testing.assert_array_equal(base[key], alt[key])

    def test_terminal_episode_id_and_cooldown_reset_without_net_increase(self):
        builder = FeatureBuilder()
        row = trace_row(1)
        row["allies"]["u0"][4] = 10.
        live = payload_from(row)
        del live["state"]["episode"]  # TeamMatch removes this field before act().
        builder.build(live, BASE)
        builder.commit(EXECUTED)
        row = trace_row(2)
        row["allies"]["u0"][4] = 8.
        row["allies"]["u1"][4] = 0.
        last = builder.build(payload_from(row), BASE)
        self.assertFalse(last["reset"][:2].any())
        index = OUTCOME_FIELDS.index("cooldown_reset_observed")
        self.assertEqual(last["outcomes"][0, index], 1.)
        self.assertEqual(last["outcomes"][1, index], 0.)


if __name__ == "__main__":
    unittest.main()
