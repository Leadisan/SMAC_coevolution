"""Offline tests. All simulator and provider endpoints in the integration test are doubles."""

from __future__ import annotations

import io
import json
import sys
import unittest
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from jsonschema import ValidationError

from paper_coev.coev_v41.skills_v41 import MultiSkillCoordinatorRunner, V41CombatEnv
from paper_coev.config import TMP_ROOT
from paper_coev.protocol import digest, save_json
from paper_coev.vec_env import get_obs_layout

from . import blind_cards as bc
from . import ledger_env as ledger
from . import llm_driver as cli
from . import run_p0_p1 as run
from .coordinator_v5 import (
    GENERAL,
    SPECIALIST,
    CoordinatorV5,
    fixed_plan,
    resolve_roles,
)
from .protocol_v5 import Exclusions, candidates, information_gate, inputs, sha

LAY = get_obs_layout("protoss")
W = {s: digest(s) for s in ("regroup", GENERAL, SPECIALIST)}


def setUpModule():
    torch.set_num_threads(1)
    TMP_ROOT.mkdir(parents=True, exist_ok=True)


def observation(xy, team=None):
    o = np.zeros((5, LAY["total"]), np.float32)
    a = np.zeros((5, 11), np.float32)
    a[:, 1:6] = 1
    start = LAY["own_start"]
    o[:, start : start + 2] = 1.0
    o[:, start + 2 : start + 4] = np.array(xy) / 32.0
    for j, name in enumerate(team or ["stalker"] * 5):
        o[j, start + 4 + ["stalker", "zealot", "colossus"].index(name)] = 1
    return o, a


def compact(x=16):
    return observation([(x, 16)] * 5)


class ToyPolicy(torch.nn.Module):
    hidden_dim = 2

    def __init__(self, action):
        super().__init__()
        self.action = action

    def act_step(self, o, a, last, ids, h, deterministic=True):
        return torch.full((5,), self.action), None, None, h + 1, None


def toy_models():
    return {"regroup": ToyPolicy(1), GENERAL: ToyPolicy(2), SPECIALIST: ToyPolicy(3)}


class LedgerTests(unittest.TestCase):
    def test_private_worker_tags_native_calls(self):
        # Exercise the actual private entry point without importing a simulator.
        class Native:
            _total_steps = 0

            def step(self, actions):
                self._total_steps += 1
                return actions

        commands = iter(
            [("reset", None), ("step", ("dev_eval", [2])), ("step_auto", ("skill_train", [3]))]
        )
        worker = SimpleNamespace(_recv_obj=lambda _: next(commands))

        def loop():
            env = Native()
            self.assertEqual(worker._recv_obj(0), ("reset", None))
            for expected in ([2], [3]):
                _, actions = worker._recv_obj(0)
                self.assertEqual(env.step(actions), expected)

        worker.main = loop
        module = SimpleNamespace(worker=worker, StarCraft2Env=Native)
        with TemporaryDirectory(dir=TMP_ROOT) as d:
            journal = Path(d) / "native.steps"
            with (
                patch.dict(sys.modules, {"paper_coev.diagnostics.skill_worker_20261210": module}),
                patch.object(sys, "argv", ["worker"] * 8 + [str(journal)]),
            ):
                ledger._worker()
            self.assertEqual(ledger.read_journal(journal), Counter(dev_eval=1, skill_train=1))

    def test_nested_prefix_in_combat_auto_reset(self):
        with TemporaryDirectory(dir=TMP_ROOT) as d:
            pool = _Pool(1, Path(d) / "workers", 11)
            pool.state_shape, pool.episode_limit = 1, 20
            wrapped = ledger.aligned_combat_env(pool, device=torch.device("cpu"))
            seen = []

            def emit(self, *_):
                seen.append(self.vec.phase)
                self._advance_opening_regroup(0, None, None, None)
                seen.append(self.vec.phase)

            with (
                patch.object(V41CombatEnv, "step_auto", emit),
                patch.object(
                    V41CombatEnv,
                    "_advance_opening_regroup",
                    lambda self, *args: seen.append(self.vec.phase),
                ),
            ):
                wrapped.step_auto(None)
            self.assertEqual(seen, ["combat", "pre_option", "combat"])
            self.assertIsNone(pool.phase)
            pool.close()

    def test_native_receipts_and_failed_reconnect(self):
        with TemporaryDirectory(dir=TMP_ROOT) as d:
            path = Path(d) / "journal"
            env = SimpleNamespace(_total_steps=0)

            def native(e, acts):
                e._total_steps += 1

            with path.open("w") as stream:
                j = ledger.NativeJournal(stream)
                with self.assertRaises(RuntimeError):
                    j.call(native, env, [])
                for key in ledger.COLUMNS:
                    j.phase = key
                    j.call(native, env, [])
                self.assertEqual(ledger.read_journal(path), Counter(ledger.COLUMNS))
                j.phase = "pre_option"
                with self.assertRaises(RuntimeError):
                    j.call(lambda *_: (0, True, {}), env, [])
                with self.assertRaises(RuntimeError):
                    ledger.read_journal(path)

    def test_dynamic_modes_and_masks(self):
        o, _ = compact()
        old = ledger.regroup_task(o)
        new = ledger.regroup_task(o, "team_centroid")
        self.assertEqual(old.initial["max_distance"], 8)
        self.assertEqual(new.initial["max_distance"], 0)
        with self.assertRaises(ValueError):
            resolve_roles({"a": [True] * 5, "b": [True] * 5})
        with self.assertRaises(ValueError):
            resolve_roles({"a": [False] * 5})
        self.assertEqual(resolve_roles({"a": [True, False], "b": [False, True]}, 2), ["a", "b"])
        m = toy_models()
        del m[SPECIALIST]
        with self.assertRaises(ValueError):
            CoordinatorV5(m, W, fixed_plan("off", GENERAL), 1, "cpu")

    def test_native_terminal_during_prefix(self):
        c = CoordinatorV5(toy_models(), W, fixed_plan("all", GENERAL), 1, "cpu")
        o, a = compact()
        c.reset_envs([0], o[None], a[None])
        c.act(o[None], a[None], [0])
        with self.assertRaises(RuntimeError):
            c.get_env_telemetry(0)
        c.on_terminal(0, o, a)
        t = c.get_env_telemetry(0)
        self.assertEqual(t["option_result"]["reason"], "native_terminal")
        self.assertEqual(t["handovers"], [])
        self.assertEqual(t["skill_beats"], {"regroup": 1})

    def test_checkpoint_parity_with_frozen_v41(self):
        models = run.load_models(inputs()["K"], torch.device("cpu"))
        for successor in (GENERAL, SPECIALIST):
            for mode in ("reset", "shadow"):
                legacy = dict(
                    reset_gru_on_handover=mode == "reset",
                    combat_routing=dict(default=successor),
                    regroup=dict(enabled=True, allowed_layouts=["compact", "spread"]),
                )
                v41 = MultiSkillCoordinatorRunner(models, legacy, "protoss", 1, torch.device("cpu"))
                v5 = CoordinatorV5(models, W, fixed_plan("all", successor), 1, "cpu", gru=mode)
                o, a = compact()
                for c in (v41, v5):
                    c.reset_envs([0], o[None], a[None])
                for x in (16, 8, 8, 9):
                    o, a = compact(x)
                    expected = v41.act(o[None], a[None], [0])
                    actual = v5.act(o[None], a[None], [0])
                    np.testing.assert_array_equal(expected, actual)
                    torch.testing.assert_close(v41.h[successor], v5.hidden[successor])
                    torch.testing.assert_close(v41.last_act, v5.last)
                v5.on_terminal(0, o, a)
                t = v5.get_env_telemetry(0)
                self.assertEqual(t["skill_beats"], {"regroup": 2, successor: 2})
                self.assertEqual(t["handovers"][0]["last_action_norm"] == 0, mode == "reset")


class DriverTests(unittest.TestCase):
    def test_subprocess_stream_pass_reject_and_timeout(self):
        # This executable only prints a local fixture and has no provider dependencies.
        with TemporaryDirectory(dir=TMP_ROOT) as d:
            stub = Path(d).resolve() / "fixture"
            stub.write_text("""#!/usr/bin/env python3
import json,os,sys,time
if '--version' in sys.argv:
    print('test-fixture')
    sys.exit()
assert not os.listdir()
schema=json.loads(sys.argv[sys.argv.index('--json-schema')+1])
prompt=sys.argv[-1]
def emit(kind,**fields):
    print(json.dumps(dict(event=kind,conversation_id='test',**{kind:fields})),flush=True)
emit('init',model='gemini-4-neon-high',cwd=os.getcwd(),permission_mode='request-review',json_schema=schema)
if prompt=='timeout':
    time.sleep(30)
for step in ('user_input','agent_response' if prompt=='ok' else 'view_file','finish'):
    emit('step_update',step_type=step,conversation_id='test')
emit('result',status='SUCCESS',conversation_id='test',duration_seconds=1,
     json_schema=schema,structured_output={'choice':'X'},usage={'input_tokens':1,'output_tokens':1})
""")
            stub.chmod(0o700)
            with patch.object(cli, "AGY", stub):
                response = cli.request("ok", {"type": "object"}, Path(d) / "valid")
                self.assertEqual(response["choice"], "X")
                for prompt, error in (("bad", RuntimeError), ("timeout", TimeoutError)):
                    dest = Path(d) / prompt
                    with self.assertRaises(error):
                        cli.request(prompt, {"type": "object"}, dest, timeout=0.5)
                    self.assertFalse((dest / "response.json").exists())
                    self.assertEqual(run.read(dest / "result.json")["status"], "failed")
                    self.assertTrue((dest / "events.jsonl").exists())

    def test_received_anticontamination_fixture(self):
        d = TMP_ROOT / "agy_smoke_20261213"
        if not (d / "events.jsonl").exists():
            self.skipTest("operator's optional CLI fixture not installed")
        data = [cli.parse_json(x) for x in (d / "events.jsonl").read_bytes().splitlines()]

        def replay(events):
            a = cli.EventAudit("agy", "gemini-4-neon-high", d, run.read(d / "schema.json"))
            for e in events:
                a.feed(e)
            return a.result()

        self.assertEqual(replay(data)["decision"], "enable")
        for index, kind, key, value in [
            (1, "step_update", "step_type", "view_file"),
            (0, "init", "model", "other"),
            (0, "init", "cwd", "/"),
            (-1, "result", "status", "ERROR"),
            (1, "step_update", "conversation_id", "x"),
        ]:
            modified = deepcopy(data)
            modified[index][kind][key] = value
            with self.assertRaises(RuntimeError):
                replay(modified)
        with self.assertRaises(RuntimeError):
            replay(data[:-1])
        with self.assertRaises(RuntimeError):
            replay(data + [data[-1]])
        bad = deepcopy(data)
        bad[-1]["result"]["structured_output"]["extra"] = True
        with self.assertRaises(ValidationError):
            replay(bad)

    def test_codex_rejects_tools_and_malformed_responses(self):
        schema = bc.Codebook.make(1).schema()

        def parser():
            a = cli.EventAudit("codex", "gpt-6.3-astra", ".", schema)
            a.feed(dict(type="thread.started", thread_id="t"))
            a.feed(dict(type="turn.started"))
            return a

        for tool in ("command_execution", "mcp_tool_call", "unknown", "web_search", "file_change"):
            with self.assertRaises(RuntimeError):
                parser().feed(dict(type="item.started", item=dict(type=tool)))
        with self.assertRaises(ValueError):
            cli.parse_json('{"x":0,"x":1}')
        with self.assertRaises(ValueError):
            cli.parse_json('{"x":NaN}')
        with self.assertRaises(RuntimeError):
            parser().feed(dict(type="error"))
        a = parser()
        value = dict.fromkeys(schema["required"], "Y0")
        a.feed(dict(type="item.completed", item=dict(type="agent_message", text=json.dumps(value))))
        a.feed(dict(type="turn.completed", usage=dict(input_tokens=1, output_tokens=1)))
        self.assertEqual(a.result(), value)
        self.assertIsNone(a.reported)

    def test_command_uses_empty_workspace_and_closed_permissions(self):
        args = cli._command("agy", "agy", "model", "data", {"type": "object"}, Path("unused"))
        self.assertIn("--sandbox", args)
        self.assertIn("--disable-slash-commands", args)
        self.assertIn(
            "read_file(*)", json.loads(args[args.index("--settings") + 1])["permissions"]["deny"]
        )
        self.assertNotIn("--dangerously-skip-permissions", args)


class DesignTests(unittest.TestCase):
    def test_disjoint_seed_and_reset(self):
        ex = Exclusions()
        a, b = list(candidates("fake", 7, 2))
        ex.add(a)
        for change in (
            {"seed": a["seed"]},
            {"case_id": a["case_id"]},
            {"reset_config": a["reset_config"]},
        ):
            with self.assertRaises(ValueError):
                ex.add({**b, **change})

    def test_blinding_and_permutation(self):
        data = [
            (
                i % 12,
                [
                    dict(
                        won=int((j + i) % 3 == 0), duration=i + 1, local=None, prefix_hash="private-token"
                    )
                    for j in range(4)
                ],
            )
            for i in range(120)
        ]
        book = bc.Codebook.make(5)
        cards, permutations = bc.interventions(data, book, 100)
        self.assertEqual(set(cards), set(bc.ARMS))
        for arm in ("perm_1", "perm_2"):
            self.assertEqual(cards[arm]["pooled"], cards["measured"]["pooled"])
            self.assertEqual(sorted(permutations[arm]), list(range(120)))
        for k in cards:
            text = bc.prompt(book, cards[k])
            for word in (
                "regroup",
                "private-token",
                "spread",
                "compact",
                "combat",
                "perm_",
                "true_card",
                "case_id",
            ):
                self.assertNotIn(word, text)
        self.assertNotIn('"wins"', bc.prompt(book, cards["local"]))
        self.assertNotIn('"mean_duration"', bc.prompt(book, cards["local"]))
        self.assertEqual(len(bc.selectors(cards["measured"], book)), 2)
        with self.assertRaises(ValueError):
            book.decode({})

    def test_gate_needs_joint_changes_and_replicate_direction(self):
        def result(win, action):
            t = dict(segments=[action], actions_sha256=action)
            return dict(
                panel_sha256="panel",
                episodes=[
                    dict(
                        won=win,
                        case_id=str(i),
                        seed=i,
                        initial_state_hash=digest(i),
                        strict_restart=True,
                        opening_regime={},
                        planner_telemetry=t,
                    )
                    for i in range(30)
                ],
            )

        groups = {f"{a}_{i}": result(0, "a") for a in bc.ARMS for i in range(2)}
        groups.update({k: result(0, "a") for k in ("shrink", "global", "probe_best6", "v41")})
        for i in range(2):
            groups[f"measured_{i}"] = result(1, "b")
        self.assertTrue(information_gate(groups, 2)["feedback_gate"])
        groups["measured_1"] = result(1, "a")
        self.assertFalse(information_gate(groups, 2)["feedback_gate"])
        groups["measured_1"] = result(0, "b")
        self.assertFalse(information_gate(groups, 2)["feedback_gate"])


class _Simulator:
    """Pure in-memory worker speaking the frozen evaluator's wire protocol."""

    def __init__(self, path):
        self.stream = path.open("x")
        self.journal = ledger.NativeJournal(self.stream)
        self._total_steps = 0

    def send(self, message):
        cmd, body = message
        if cmd == "eval_mode":
            self.reply = True
        elif cmd == "eval_reset":
            spec, strict = body
            if not strict:
                raise ValueError("not strict")
            o, a = observation(spec["ally_start_positions"], spec["ally_team"])
            self.reply = o, None, a, dict(initial_state_hash=digest(spec))
            self.seed, self.t, self.history = spec["seed"], 0, []
        elif cmd == "step":
            self.journal.phase, actions = body
            self.reply = self.journal.call(type(self).step, self, actions)
        elif cmd == "close":
            self.close()
        else:
            raise ValueError(cmd)

    def step(self, actions):
        self.t += 1
        self._total_steps += 1
        self.history.append(actions[0])
        o, a = compact(8)
        won = (self.seed + sum(self.history)) % 7 < 3
        return o, None, a, 0.0, self.t == (3 + self.seed % 2), dict(battle_won=won)

    def recv(self):
        return self.reply

    def close(self):
        self.stream.close()


class _Pool(ledger.LedgerEnv):
    def __init__(self, n_envs, directory, base_seed):
        self.race, self.n_envs, self.n_agents, self.n_actions = "protoss", n_envs, 5, 11
        self.obs_shape = LAY["total"]
        self.phase, self.runner, self._closed = None, None, False
        self.procs = []
        directory.mkdir(parents=True, exist_ok=False)
        self.logs = [directory / f"worker_{i}.steps" for i in range(n_envs)]
        self.parents = [ledger._Channel(_Simulator(p), self, i) for i, p in enumerate(self.logs)]


def _request(prompt, schema, attempt, provider, model):
    """No credential or CLI access. Produce a synthetic, replayable event file."""
    attempt.mkdir(parents=True)
    (attempt / "prompt.txt").write_text(prompt)
    save_json(attempt / "schema.json", schema)
    ids = schema["required"]
    choice = int(digest(prompt)[:6], 16) % 4
    output = {k: f"Y{choice}" for k in ids}
    session = digest(str(attempt))
    save_json(attempt / "request.json", dict(status="started", provider=provider, model_requested=model))
    events = [
        dict(
            event="init",
            conversation_id=session,
            init=dict(model=model, cwd="/offline", permission_mode="request-review", json_schema=schema),
        ),
        *[
            dict(event="step_update", step_update=dict(step_type=k, conversation_id=session))
            for k in ("user_input", "agent_response", "finish")
        ],
        dict(
            event="result",
            result=dict(
                conversation_id=session,
                status="SUCCESS",
                json_schema=schema,
                structured_output=output,
                usage=dict(input_tokens=1, output_tokens=1),
                duration_seconds=0,
            ),
        ),
    ]
    path = attempt / "events.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in events))
    save_json(attempt / "response.json", output)
    save_json(
        attempt / "result.json",
        dict(
            status="complete",
            provider=provider,
            model_requested=model,
            conversation_id=session,
            model_reported=model,
            cwd="/offline",
            returncode=0,
            version="fixture",
            events_sha256=sha(path),
            schema_sha256=digest(schema),
            response_sha256=digest(output),
            prompt_sha256=sha(attempt / "prompt.txt"),
            usage=events[-1]["result"]["usage"],
        ),
    )


class EndToEnd(unittest.TestCase):
    def test_offline_full_matrix_resume_and_verify(self):
        args = SimpleNamespace(
            n_envs=3,
            seed=12130000,
            model=cli.MODELS["agy"],
            backend="agy",
            device="cpu",
            repeats=2,
            through="measure",
            verify=False,
        )
        frozen = inputs()
        with (
            TemporaryDirectory(dir=TMP_ROOT) as out,
            redirect_stdout(io.StringIO()),
            patch.object(run, "LedgerEnv", _Pool),
            patch.object(run, "load_models", return_value=toy_models()),
            patch.object(cli, "request", side_effect=_request) as endpoint,
            patch.object(run.Exclusions, "historical", side_effect=lambda *args: Exclusions()),
        ):
            root = Path(out)
            run.Experiment(args, root, frozen).run()
            endpoint.assert_not_called()
            self.assertEqual(run.read(root / "measure_complete.json")["games"], 720)
            self.assertEqual(run.read(root / "p0_complete.json")["games"], 96)
            args.through = "select"
            run.Experiment(args, root, frozen).run()
            self.assertEqual(endpoint.call_count, 10)
            data = run.read(root / "audit.json")
            self.assertGreater(data["steps"]["dev_eval"], 0)
            self.assertEqual(sum(data["steps"].values()), data["steps"]["dev_eval"])
            self.assertEqual(set(x["n"] for x in data["selection"].values()), {200})
            args.verify = True
            run.Experiment(args, root, frozen).run()
            self.assertEqual(endpoint.call_count, 10)
            path = next((root / "evals").glob("off_*.json"))
            corrupt = run.read(path)
            corrupt["episodes"][0]["planner_telemetry"]["step_count"] += 1
            save_json(path, corrupt)
            with self.assertRaises(ValueError):
                run.Experiment(args, root, frozen).run()


if __name__ == "__main__":
    unittest.main()
