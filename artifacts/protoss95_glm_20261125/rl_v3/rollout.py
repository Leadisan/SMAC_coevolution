"""NumPy-only, frozen-G native collection. Never starts work on import.

Each NPZ is a complete recurrent episode (or an explicitly bootstrapped
collector truncation). SC2's 200-step task timeout is a terminal loss, not a
collector truncation. Grouping changes only sampling; rewards remain win/0.
"""
import argparse
from copy import deepcopy
import gzip
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rl_v3.baseline import FrozenG, HERE, ROOT, STUDY, verify_g, sha256, poison_globals_for_test, assert_clean_g
from rl_v3.features import FeatureBuilder
from rl_v3.features import normalize_public
from rl_v3.contracts import Binding, ContractHistory, ExitDecision, binding_features, binding_record
from rl_v3.paths import output_path, configure_runtime

configure_runtime()


def sampling_seeds(seed, group_size):
    if group_size < 1:
        raise ValueError('group_size must be positive')
    return [int(x.generate_state(1, dtype=np.uint64)[0])
            for x in np.random.SeedSequence(seed).spawn(group_size)]


def probabilities(logits):
    x = np.asarray(logits, np.float64)
    p = np.exp(x - x.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


class PairOption:
    """Stable A/B binding, with either the original static trigger or an adapter.

    An empty intersection releases BOTH actors to G; it never inserts an action
    forbidden by the contract. Hard and soft adapter exits both release before
    sampling, whereas the learned termination head is a recorded policy choice.
    """
    def __init__(self, enabled=True, units=(0, 1), start_step=None, target=None, min_steps=2, max_steps=6,
                 adapter=None):
        if len(units) != 2 or len(set(units)) != 2 or any(i not in range(5) for i in units):
            raise ValueError('Two distinct allied slots are required')
        if not 2 <= min_steps <= max_steps <= 6:
            raise ValueError('2 <= min_steps <= max_steps <= 6 required')
        if start_step is not None and (type(start_step) is not int or start_step < 0):
            raise ValueError('start_step must be a nonnegative decision index')
        if target is not None and target not in ['e%d' % i for i in range(5)]:
            raise ValueError('Invalid target slot')
        self.enabled, self.units = enabled, tuple(units)
        self.start_step, self.target = start_step, target
        self.min_steps, self.max_steps = min_steps, max_steps
        self.adapter = adapter
        self.reset()

    def reset(self):
        self.active, self.started, self.elapsed = False, False, 0
        self.reason = 'not_triggered'
        self.binding, self.exit_kind = None, ''
        self.exited_binding = None
        self.last_exit_step, self.current_step = -1, -1
        if self.adapter is not None and hasattr(self.adapter, 'reset'):
            self.adapter.reset()

    def _invalid(self, state, binding):
        if not all(state['allies'].get('u%d' % i, {}).get('alive', False) for i in binding.units):
            return 'role_dead'
        if binding.target_enemy is not None and binding.target_enemy not in state['visible_enemies']:
            return 'target_not_visible'
        if binding.protect_ally is not None and not state['allies'].get(binding.protect_ally, {}).get('alive', False):
            return 'protected_ally_dead'
        if state.get('terminal', False) or state.get('steps_remaining', 1) <= 0:
            return 'episode_end'
        return None

    def update(self, step, state, history=None, allow_bind=True):
        self.current_step = step
        proposal = None
        if self.enabled and self.adapter is not None and allow_bind:
            proposal = self.adapter.try_bind(step, deepcopy(state), deepcopy(history or ContractHistory()))
        if self.active:
            reason = self._invalid(state, self.binding)
            decision = None
            if self.adapter is not None:
                identity = self._identity()
                decision = self.adapter.check_exit(step, deepcopy(state), self.binding)
                self._assert_identity(identity)
                if decision is not None and not isinstance(decision, ExitDecision):
                    raise TypeError('check_exit must return ExitDecision or None')
            if reason or self.elapsed >= self.max_steps:
                self.cancel(decision.reason if decision is not None and decision.kind == 'hard'
                            else reason or 'max_steps')
            elif decision is not None:
                self.cancel(decision.reason, decision.kind)
        if (self.enabled and self.adapter is not None and allow_bind and not self.active
                and self.last_exit_step != step and proposal is not None):
            if isinstance(proposal, dict):
                proposal = Binding(**proposal)
            if not isinstance(proposal, Binding):
                raise TypeError('try_bind must return Binding or None')
            reason = self._invalid(state, proposal)
            if reason:
                self.cancel('invalid_start:' + reason, binding=proposal)
            else:
                self.binding = deepcopy(proposal)
                self.binding.started_at = step
                self.units, self.target = self.binding.units, self.binding.target_enemy
                self.min_steps, self.max_steps = self.binding.min_steps, self.binding.max_steps
                self.active, self.started, self.elapsed = True, True, 0
                self.reason, self.exit_kind = 'active', ''
        if (self.enabled and self.adapter is None and allow_bind and not self.started
                and self.start_step is not None and step >= self.start_step):
            self.started = True
            binding = Binding(self.units, self.target, contract_id='static', min_steps=self.min_steps,
                              max_steps=self.max_steps, started_at=step)
            if self._invalid(state, binding) is None:
                self.binding = binding
                self.active, self.reason = True, 'active'
            else:
                self.cancel('invalid_start', binding=binding)
        return self.features()[0]

    def _identity(self):
        b = self.binding
        return (b.units, b.target_enemy, b.protect_ally, b.contract_id, b.min_steps, b.max_steps, b.started_at)

    def _assert_identity(self, identity):
        if self._identity() != identity:
            raise ValueError('adapter changed binding identity during an active option')

    def features(self):
        return binding_features(self.binding if self.active else None)

    def effective_mask(self, step, state, legal):
        effective = np.array(legal, dtype=bool, copy=True)
        if self.active and self.adapter is not None:
            identity = self._identity()
            allowed = np.asarray(self.adapter.action_mask(step, deepcopy(state), self.binding, effective.copy()))
            self._assert_identity(identity)
            if allowed.dtype != bool or allowed.shape not in ((2, 11), (5, 11)):
                raise ValueError('contract mask must be boolean [2,11] (A,B) or [5,11]')
            if allowed.shape == (5, 11):
                allowed = allowed[list(self.units)]
            effective[list(self.units)] &= allowed
            if not effective[list(self.units)].any(axis=-1).all():
                self.cancel('empty_contract_mask')
                return np.array(legal, dtype=bool, copy=True)
        return effective

    def cancel(self, reason='external_cancel', kind='hard', binding=None):
        self.exited_binding = deepcopy(binding if binding is not None else self.binding if self.active else None)
        self.active, self.reason = False, reason
        self.exit_kind, self.last_exit_step = kind, self.current_step


class LearningTeam:
    def __init__(self, policy=None, mode='full_team', sample_seed=0, greedy=False,
                 option=None, shadow=False, hybrid_cfg=None):
        if mode not in ('full_team', 'pair_option', 'combat_after_muster', 'hybrid'):
            raise ValueError(mode)
        if mode in ('full_team', 'combat_after_muster', 'hybrid') and policy is None:
            raise ValueError(mode + ' needs an exported neural policy')
        self.policy, self.mode, self.greedy = policy, mode, (True if mode=='hybrid' else greedy)
        self.hybrid = None
        if mode=='hybrid':
            from rl_v3.hybrid_policy import HybridPolicy
            self.hybrid = HybridPolicy(hybrid_cfg)
        self.rng = np.random.default_rng(sample_seed)
        self.option = option or PairOption(enabled=False)
        self.option.reset()
        self.baseline = FrozenG()
        self.initial_globals = deepcopy(self.baseline.snapshot)
        assert_clean_g(self.baseline)
        self.shadow = FrozenG() if shadow else None
        self.builder, self.hidden, self.records = FeatureBuilder(), None, []
        self.critic_hidden = None
        self.combat_started, self.combat_start_step = False, None
        self.telemetry, self.equal_commands = {}, 0
        self.history = ContractHistory()

    def _phase(self, step):
        """Use G's public-history scheduler, never environment hidden state/labels."""
        phase = getattr(self.baseline, 'telemetry', {}).get('phase', '')
        if self.mode in ('combat_after_muster','hybrid'):
            if phase not in ('start', 'muster', 'combat'):
                raise ValueError('frozen G did not expose a recognized public phase')
            if phase == 'combat' and not self.combat_started:
                self.combat_started, self.combat_start_step = True, step
        return phase

    def _policy_step(self, feat):
        frame = {k: np.asarray(v)[None] for k, v in feat.items()}
        if self.critic_hidden is None:
            return self.policy.step(frame, self.hidden)
        return self.policy.step(frame, self.hidden, critic_hidden=self.critic_hidden)

    def act(self, payload, base_actions):
        base = np.asarray(self.baseline.act(payload, base_actions), np.int64)
        step = len(self.records)
        phase = self._phase(step)
        self.history.base_action = base.copy()
        native_legal = normalize_public(payload).legal
        if self.mode == 'pair_option':
            self.option.update(step, payload['state'], self.history)
            effective = self.option.effective_mask(step, payload['state'], native_legal)
            roles, enemy_roles, protected = self.option.features()
        else:
            effective = native_legal.copy()
            roles, enemy_roles, protected = binding_features(None)
        bound = binding_record(self.option.binding if self.mode == 'pair_option' and self.option.active else None)
        feat = self.builder.build(payload, base, roles=roles, enemy_roles=enemy_roles, protected_mask=protected)
        if self.policy is None:
            output = dict(values=np.zeros(1), termination_logits=np.zeros(1))
        else:
            output = self._policy_step(feat)
            self.hidden = output['final_hidden']
            self.critic_hidden = output.get('final_critic_hidden')
        commands, control = base.copy(), np.zeros(5, bool)
        terminate, term_mask, logp = False, False, 0.
        if self.mode == 'full_team' or (self.mode == 'combat_after_muster' and self.combat_started):
            control = feat['alive'].copy()
        elif self.mode == 'pair_option' and self.option.active:
            if self.policy is None:
                raise ValueError('An active pair option requires a neural policy')
            term_mask = (self.option.elapsed >= self.option.min_steps
                         and getattr(self.option.binding, 'allow_termination', True))
            if term_mask:
                z = float(output['termination_logits'][0])
                p_stop = float(np.exp(-np.logaddexp(0., -z)))
                terminate = z >= 0 if self.greedy else self.rng.random() < p_stop
                logp += float(-np.logaddexp(0., -z if terminate else z))
            if terminate:
                self.option.cancel('learned_handover', 'learned')
            else:
                control[list(self.option.units)] = True
                self.option.elapsed += 1
        if control.any():
            probs = probabilities(np.where(effective, output['logits'][0], -1e9))
            for i in np.flatnonzero(control):
                commands[i] = int(np.argmax(probs[i])) if self.greedy else int(self.rng.choice(11, p=probs[i]))
                logp += float(np.log(max(probs[i, commands[i]], 1e-300)))
        if self.mode=='hybrid' and self.combat_started:
            commands = np.asarray(self.hybrid.choose(payload['state'], base, output['logits'][0]), np.int64)
            # Search/greedy interventions have no on-policy PPO likelihood.
            control[:] = False
        if not np.all(feat['legal'][np.arange(5), commands]):
            raise AssertionError('Illegal final action')
        if self.mode in ('pair_option', 'combat_after_muster') and not np.array_equal(commands[~control], base[~control]):
            raise AssertionError('Non-participants must execute G exactly')
        if self.shadow is not None:
            expected = self.shadow.act(payload, base_actions)
            if commands.tolist() != expected:
                raise AssertionError(('G shadow mismatch', step, commands.tolist(), expected))
            self.equal_commands += 5
        self.builder.commit(commands)
        self.history = ContractHistory(deepcopy(payload['state']), base.copy(), commands.copy())
        record = {k: np.array(v, copy=True) for k, v in feat.items()}
        exited = binding_record(self.option.exited_binding if self.option.last_exit_step == step else None)
        record.update(actions=commands.copy(), control_mask=control, effective_legal=effective,
                      g_phase=np.asarray(phase), combat_started=np.bool_(self.combat_started),
                      binding_units=np.asarray(bound['units'], np.int64),
                      bound_enemy=np.int64(bound['target_enemy']), protected_ally=np.int64(bound['protect_ally']),
                      contract_id=np.asarray(bound['contract_id']),
                      exited_units=np.asarray(exited['units'], np.int64),
                      exited_enemy=np.int64(exited['target_enemy']), exited_protected=np.int64(exited['protect_ally']),
                      exited_contract_id=np.asarray(exited['contract_id']),
                      exit_kind=np.asarray(self.option.exit_kind if self.option.last_exit_step == step else ''),
                      exit_reason=np.asarray(self.option.reason if self.option.last_exit_step == step else ''),
                      old_log_prob=np.float32(logp),
                      old_values=np.float32(output['values'][0]), rewards=np.float32(0),
                      terminated=np.bool_(False), truncated=np.bool_(False),
                      termination_action=np.int64(terminate), termination_mask=np.bool_(term_mask))
        self.records.append(record)
        self.telemetry = dict(mode=self.mode, pair_reason=self.option.reason, roles=roles.tolist(), binding=bound,
                              g_phase=phase, combat_started=self.combat_started,
                              exited_binding=exited,
                              effective_legal=effective.tolist(),
                              base_action=base.tolist(), exec_action=commands.tolist())
        return commands.tolist()

    def final_observation(self, payload, base_actions, bootstrap=False):
        # Once, after the last real command: observe its consequence, never commit
        # a fabricated next action. This also records the terminal transition.
        # On true termination a legal placeholder avoids advancing G. On a
        # collector cutoff the supplied proposals must be the real next ones.
        base = (np.asarray(self.baseline.act(payload, base_actions), np.int64) if bootstrap else
                [1 if payload['state']['allies']['u%d' % i]['alive'] else 0 for i in range(5)])
        if bootstrap:
            self._phase(len(self.records))
        if self.mode == 'pair_option':
            if not bootstrap and self.option.active:
                self.option.current_step = len(self.records)
                self.option.cancel('episode_end')
            elif bootstrap:
                # Reconstruct the next pre-action decision context, including a
                # possible new binding or an empty-mask release. Do not sample.
                self.history.base_action = np.asarray(base, np.int64)
                self.option.update(len(self.records), payload['state'], self.history)
                self.option.effective_mask(len(self.records), payload['state'], normalize_public(payload).legal)
            roles, enemy_roles, protected = self.option.features()
        else:
            roles, enemy_roles, protected = binding_features(None)
        feat = self.builder.build(payload, base, roles=roles, enemy_roles=enemy_roles, protected_mask=protected)
        value = 0.
        if bootstrap and self.policy is not None:
            out = self._policy_step(feat)
            value = float(out['values'][0])
        return feat, value


def truncated_observation(match, team):
    """Obtain the real next G proposal, aborting before controller commit/SC2.step.

    This is used only after collection has stopped and immediately before close.
    Planner state may advance; no extra environment action is sent or recorded.
    """
    class Captured(BaseException):
        pass

    class Preview:
        result = None

        def act(self, payload, proposals):
            self.result = team.final_observation(payload, proposals, bootstrap=True)
            raise Captured()

    preview = Preview()
    previous_team = match.team
    previous_steps = getattr(match, 'steps', None)
    match.team = preview
    try:
        try:
            match.step()
        except Captured:
            if previous_steps is not None and match.steps != previous_steps:
                raise AssertionError('Bootstrap preview advanced the environment')
            return preview.result
        raise AssertionError('Bootstrap preview did not stop before environment step')
    finally:
        match.team = previous_team


def native_runtime(output):
    """Initialize archived public-observation runner without importing old RL."""
    sys.dont_write_bytecode = True
    output = output_path(output)
    temporary = configure_runtime()
    os.environ.update(SC2PATH=str(ROOT / 'StarCraftII'), TMPDIR=str(temporary),
                      PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    import tempfile
    tempfile.tempdir = str(temporary)
    sys.path.insert(0, str(ROOT / 'SMAC_skills/sc2_skill_adapter'))
    sys.path.insert(0, str(ROOT / 'artifacts/route_return_v2_20261119/evaluation'))
    from evaluate import previous_helpers
    previous_helpers()
    sys.path.insert(0, str(ROOT / 'artifacts/timing_cycle_20261119/runtime'))
    sys.path.insert(0, str(ROOT / 'artifacts/team_tactics_20261119/eval'))
    from timing_runtime import CONTRACT, make_policy
    from team_match import TeamMatch
    from bridge.scenarios import generate_manifest, validate_manifest
    return TeamMatch, CONTRACT, make_policy, generate_manifest, validate_manifest


def write_shard(path, team, metadata, terminal_features, bootstrap):
    if not team.records:
        raise ValueError('Empty rollout')
    data = {key: np.stack([r[key] for r in team.records]) for key in team.records[0]}
    data.update(bootstrap_value=np.float32(bootstrap), model_sha256=np.asarray(metadata['model_sha256']),
                metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)))
    for k in ('outcomes', 'prev_base_action', 'prev_exec_action'):
        data['terminal_' + k] = terminal_features[k]
    path = output_path(path)
    if path.exists():
        raise FileExistsError(path)
    np.savez_compressed(path, **data)


def run_episode(scenario, env_args, folder, policy=None, model_sha256='', mode='pair_option',
                sample_seed=0, greedy=False, option=None, shadow=False, max_steps=None,
                group_id=0, group_member=0, purpose='training', manifest_source=None, hybrid_cfg=None):
    if max_steps is not None and (type(max_steps) is not int or max_steps <= 0):
        raise ValueError('max_steps must be a positive integer')
    folder = output_path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    TeamMatch, contract_path, make_policy, _, _ = native_runtime(folder.parent)
    match = None
    native_process = None
    team = LearningTeam(policy, mode, sample_seed, greedy, option, shadow, hybrid_cfg)
    last_row = None
    try:
        match = TeamMatch(scenario, env_args, folder, json.loads(contract_path.read_text()),
                          make_policy('K1'), plan='injured', rng_seed=scenario['sc2_seed'])
        match.team = team
        native_process = match.env.env._sc2_proc
        with gzip.open(folder / 'public_trace.jsonl.gz', 'xt') as stream:
            while not match.done:
                before = deepcopy(match.payload)
                row, _ = match.step()
                last_row = row
                if row['observation_errors']:
                    raise AssertionError(row['observation_errors'])
                stream.write(json.dumps(dict(payload=before, base_action=team.records[-1]['base_action'].tolist(),
                                             exec_action=row['actions'], roles=team.records[-1]['roles'].tolist(),
                                             enemy_roles=team.records[-1]['enemy_roles'].tolist(),
                                             protected_mask=team.records[-1]['protected_mask'].tolist(),
                                             effective_legal=team.records[-1]['effective_legal'].tolist(),
                                             g_phase=team.telemetry['g_phase'],
                                             combat_started=team.combat_started,
                                             binding=team.telemetry['binding'],
                                             exited_binding=team.telemetry['exited_binding'],
                                             exit_kind=str(team.records[-1]['exit_kind']),
                                             exit_reason=str(team.records[-1]['exit_reason'])),
                                        separators=(',', ':')) + '\n')
                if max_steps is not None and match.steps >= max_steps and not match.done:
                    break
        is_truncated = not match.done
        final, bootstrap = (truncated_observation(match, team) if is_truncated else
                            team.final_observation(match.payload, match.previous, bootstrap=False))
        if match.done:
            episode = match.finish(folder / 'episode.SC2Replay')
            if not episode['complete'] or not episode['balance_audit']['passed']:
                raise AssertionError('Native episode did not complete cleanly')
        else:
            episode = dict(outcome='collector_truncation', steps=match.steps, complete=False,
                           initial_state_sha256=match.initial_state_sha256, sc2_seed=scenario['sc2_seed'])
        from rl_v3.learning_extensions import terminal_hp_ratios
        terminal_hp = terminal_hp_ratios(match.env.env) if match.done else None
        match.close()
        if native_process is not None and native_process.running:
            native_process.close()
        process_closed = native_process is not None and not bool(native_process.running)
        if not process_closed:
            raise RuntimeError('Native SC2 process was not closed')
        team.records[-1]['rewards'] = np.float32(episode['outcome'] == 'win')
        team.records[-1]['terminated'] = np.bool_(match.done)
        team.records[-1]['truncated'] = np.bool_(is_truncated)
        metadata = dict(schema='rl-v3-episode-v3', purpose=purpose, mode=mode, model_sha256=model_sha256,
                        sampling='hybrid_greedy_search' if mode=='hybrid' else 'greedy' if greedy else 'categorical_temperature_1',
                        hybrid_config=team.hybrid.cfg if team.hybrid else None, terminal_hp=terminal_hp,
                        sample_seed=int(sample_seed), sc2_seed=int(scenario['sc2_seed']),
                        initial_state_sha256=match.initial_state_sha256, scenario_sha256=scenario['sha256'],
                        group_id=group_id, group_member=group_member, g_arm_sha256=sha256(STUDY / 'trials/arms/k_kiteafter.json'),
                        option=dict(units=list(team.option.units), target=team.option.target,
                                    start_step=team.option.start_step, min_steps=team.option.min_steps,
                                    max_steps=team.option.max_steps, enabled=team.option.enabled,
                                    adapter=None if team.option.adapter is None else
                                    type(team.option.adapter).__module__ + ':' + type(team.option.adapter).__name__),
                        final_option=dict(active=team.option.active, reason=team.option.reason,
                                          exit_kind=team.option.exit_kind,
                                          exited_binding=binding_record(team.option.exited_binding)),
                        combat_start_step=team.combat_start_step, manifest_source=manifest_source,
                        outcome=episode['outcome'], episode_steps=match.steps)
        write_shard(folder / 'episode.npz', team, metadata, final, bootstrap)
        result = dict(episode=episode, metadata=metadata, g_equal_commands=team.equal_commands,
                      initial_globals=team.initial_globals, option_reason=team.option.reason,
                      native_process_closed=process_closed,
                      actions_sha256=hashlib.sha256(np.stack([r['actions'] for r in team.records]).astype('<i8').tobytes()).hexdigest(),
                      public_trace_sha256=sha256(folder / 'public_trace.jsonl.gz'))
        (folder / 'result.json').write_text(json.dumps(result, indent=2))
        return result
    finally:
        if match is not None:
            match.close()
        if native_process is not None and native_process.running:
            native_process.close()


def smoke(output, weights=None):
    """Exactly two native games matched to G's pre-existing frozen development trace."""
    output = output_path(output)
    proof = verify_g()
    _, _, _, _, validate = native_runtime(output)
    manifest = json.loads((STUDY / 'trials/manifests/dev1.json').read_text())
    validate(manifest)
    env_args = manifest['env_args']
    archived = STUDY / 'trials/games/dev1/k_kiteafter/001'
    archived = archived / str(json.loads((archived / 'complete.json').read_text())['attempt'])
    reference = json.loads((archived / 'result.json').read_text())
    assert reference['arm_sha'] == proof['arm_sha256']
    assert sha256(archived / 'trace.jsonl.gz') == reference['trace_sha']
    with gzip.open(archived / 'trace.jsonl.gz', 'rt') as stream:
        reference_actions = np.asarray([json.loads(line)['actions'] for line in stream], dtype=np.int64)
    policy = None
    if weights:
        from rl_v3.numpy_inference import NumpyPolicy
        policy = NumpyPolicy.load(weights)
    results = []
    for i, enabled in enumerate((False, True)):
        poison_globals_for_test()
        result = run_episode(manifest['episodes'][0], env_args, output / ('game%d' % (i+1)),
                             policy=policy, model_sha256=sha256(weights) if weights else '',
                             mode='pair_option', sample_seed=981 + i, option=PairOption(enabled=enabled), shadow=True,
                             purpose='smoke')
        results.append(result)
        assert result['metadata']['initial_state_sha256'] == reference['episode']['initial_state_sha256']
        with np.load(output / ('game%d' % (i+1)) / 'episode.npz') as data:
            assert np.array_equal(data['actions'], reference_actions), 'Frozen archived G command mismatch'
    assert results[0]['metadata']['initial_state_sha256'] == results[1]['metadata']['initial_state_sha256']
    with np.load(output / 'game1/episode.npz') as a, np.load(output / 'game2/episode.npz') as b:
        assert np.array_equal(a['actions'], b['actions']), 'Cross-game contamination'
        assert not a['control_mask'].any() and not b['control_mask'].any()
    proof.update(games=2, per_game_commands=[x['g_equal_commands'] for x in results],
                 per_game_steps=[x['episode']['steps'] for x in results],
                 command_agreement=1.0, same_initial_state=True, cross_game_actions_equal=True,
                 archived_g_command_agreement=1.0, archived_reference_trace_sha256=reference['trace_sha'],
                 global_poison_reset=True, native_process_closed=all(r['native_process_closed'] for r in results))
    (output / 'smoke_report.json').write_text(json.dumps(proof, indent=2))
    print(json.dumps(proof, sort_keys=True), flush=True)
    return proof


def load_adapter(spec):
    if spec == 'P0_INTERCEPT':
        from rl_v3.p0_intercept import P0Intercept
        return P0Intercept()
    import importlib
    module, separator, factory = spec.partition(':')
    if not separator or not module or not factory:
        raise ValueError('Expected module:factory or P0_INTERCEPT')
    adapter = getattr(importlib.import_module(module), factory)()
    if not all(callable(getattr(adapter, name, None)) for name in ('try_bind', 'action_mask', 'check_exit')):
        raise TypeError('Invalid ContractAdapter')
    return adapter


def select_manifest(path, validate, start=0, count=None):
    """Validate the entire immutable source, then select zero-based list positions.

    The saved source manifest is unmodified. Original record indices and sampling
    identities remain available even if the input itself is a curriculum subset.
    """
    path = Path(path).expanduser().resolve()
    raw = path.read_bytes()
    manifest = json.loads(raw)
    validate(manifest)
    args = manifest['env_args']
    cap = args['capability_config']
    if args['map_name'] != '10gen_protoss' or (cap['n_units'], cap['n_enemies']) != (5,5):
        raise ValueError('rl_v3 requires a Protoss 5v5 manifest')
    records = manifest['episodes']
    indices, seeds = set(), set()
    for row in records:
        index, seed = row.get('index'), row.get('sc2_seed')
        if type(index) is not int or index < 0 or index in indices:
            raise ValueError('manifest episode indices must be unique nonnegative integers')
        if type(seed) is not int or seed < 0 or seed in seeds:
            raise ValueError('manifest SC2 seeds must be unique nonnegative integers')
        indices.add(index)
        seeds.add(seed)
    if type(start) is not int or not 0 <= start < len(records):
        raise ValueError('--start must identify an existing zero-based manifest position')
    if count is None:
        count = len(records)-start
    if type(count) is not int or count <= 0 or start+count > len(records):
        raise ValueError('--count must select a positive in-bounds interval')
    positions = list(range(start, start+count))
    provenance = dict(path=str(path), file_sha256=hashlib.sha256(raw).hexdigest(),
                      manifest_sha256=manifest['sha256'], start=start, count=count,
                      positions=positions, episode_indices=[records[j]['index'] for j in positions])
    return manifest, positions, provenance


def manifest_sampling_seeds(sample_seed, position, group_size):
    """Same source position gets the same random streams under any worker slicing."""
    if type(sample_seed) is not int or sample_seed < 0 or type(position) is not int or position < 0:
        raise ValueError('sampling seed and source position must be nonnegative integers')
    anchor = np.random.SeedSequence([sample_seed, position]).generate_state(1, dtype=np.uint64)[0]
    return sampling_seeds(int(anchor), group_size)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--weights', type=Path)
    p.add_argument('--mode', choices=('full_team', 'pair_option', 'combat_after_muster', 'hybrid'), default='full_team')
    p.add_argument('--hybrid-cfg', help='JSON file, JSON object or comma-separated search parameters')
    p.add_argument('--episodes', type=int, help='Number of generated initial states (default 1); excludes --manifest')
    p.add_argument('--manifest', type=Path, help='Pre-generated validated scenario manifest')
    p.add_argument('--start', type=int, default=0, help='Zero-based source manifest position')
    p.add_argument('--count', type=int, help='Source manifest interval length; default all remaining')
    p.add_argument('--group-size', type=int, default=1)
    p.add_argument('--require-distinct-groups', action='store_true', help='Fail if a group repeats an executed action sequence')
    p.add_argument('--opening-seed', type=int, help='Generated manifest seed (default 327600000)')
    p.add_argument('--sample-seed', type=int, default=172)
    p.add_argument('--greedy', action='store_true')
    p.add_argument('--pair-units', default='0,1')
    p.add_argument('--pair-start-step', type=int)
    p.add_argument('--pair-target')
    p.add_argument('--pair-max-steps', type=int, default=6)
    p.add_argument('--pair-min-steps', type=int, default=2)
    p.add_argument('--contract-adapter', help='P0_INTERCEPT or module:zero_argument_factory; replaces static pair trigger')
    p.add_argument('--max-steps', type=int, help='Collector cutoff; bootstrap instead of calling it a loss')
    p.add_argument('--baseline', action='store_true', help='Collect G demonstrations with option disabled')
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    args.output = output_path(args.output)
    def stop(signum, frame):
        raise KeyboardInterrupt('Termination signal %s' % signum)
    signal.signal(signal.SIGTERM, stop)
    if args.smoke:
        smoke(args.output, args.weights)
        return
    if (args.episodes is not None and args.episodes < 1) or args.group_size < 1 or ((args.greedy or args.mode=='hybrid') and args.group_size > 1):
        p.error('Positive episode/group sizes; grouping requires stochastic execution')
    if args.manifest and (args.episodes is not None or args.opening_seed is not None):
        p.error('--manifest cannot be combined with --episodes or --opening-seed')
    if not args.manifest and (args.start != 0 or args.count is not None):
        p.error('--start/--count require --manifest')
    if args.max_steps is not None and args.max_steps <= 0:
        p.error('--max-steps must be positive')
    if args.baseline:
        args.mode = 'pair_option'
    elif args.weights is None:
        p.error('--weights required unless --baseline')
    if args.contract_adapter and args.mode != 'pair_option':
        p.error('--contract-adapter requires --mode pair_option')
    args.output.mkdir(parents=True, exist_ok=False)
    proof = verify_g()
    _, _, _, generate, validate = native_runtime(args.output)
    if args.manifest:
        manifest, positions, provenance = select_manifest(args.manifest, validate, args.start, args.count)
        env_args = manifest['env_args']
        (args.output / 'selection.json').write_text(json.dumps(provenance, indent=2))
    else:
        env_args = json.loads((ROOT / 'artifacts/dual_track_20261122/protoss/manifests/learn.json').read_text())['env_args']
        manifest = generate(env_args, args.episodes or 1, args.opening_seed if args.opening_seed is not None else 327600000)
        validate(manifest)
        positions, provenance = list(range(len(manifest['episodes']))), None
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    policy = None
    weight_sha = sha256(args.weights) if args.weights else ''
    if args.weights is not None:
        from rl_v3.numpy_inference import NumpyPolicy
        policy = NumpyPolicy.load(args.weights)
        if sha256(args.weights) != weight_sha:
            raise ValueError('Model changed while loading')
    seed_groups = np.random.SeedSequence(args.sample_seed).spawn(len(positions))
    results = []
    groups = []
    for offset, j in enumerate(positions):
        scene = manifest['episodes'][j]
        initial = None
        seeds = (manifest_sampling_seeds(args.sample_seed,j,args.group_size) if provenance is not None else
                 sampling_seeds(int(seed_groups[offset].generate_state(1)[0]), args.group_size))
        source = (dict(path=provenance['path'], file_sha256=provenance['file_sha256'],
                       manifest_sha256=manifest['sha256'], position=j, episode_index=scene['index'])
                  if provenance is not None else None)
        for k, seed in enumerate(seeds):
            adapter = load_adapter(args.contract_adapter) if args.contract_adapter else None
            opt = PairOption(enabled=not args.baseline, units=tuple(map(int, args.pair_units.split(','))),
                             start_step=args.pair_start_step, target=args.pair_target,
                             min_steps=args.pair_min_steps, max_steps=args.pair_max_steps, adapter=adapter)
            result = run_episode(scene, env_args, args.output / ('g%04d_m%02d' % (j, k)), policy,
                                 weight_sha, args.mode, seed, args.greedy, opt,
                                 max_steps=args.max_steps, group_id=j, group_member=k, manifest_source=source, hybrid_cfg=args.hybrid_cfg)
            digest = result['metadata']['initial_state_sha256']
            if initial is not None and digest != initial:
                raise AssertionError('Grouped initial states differ')
            initial = digest
            results.append(result)
            print('complete', j, k, result['episode']['outcome'], flush=True)
        unique = len({r['actions_sha256'] for r in results[-args.group_size:]})
        group = dict(group_id=j, episode_index=scene['index'], initial_state_sha256=initial, sample_seeds=seeds,
                     unique_action_trajectories=unique, repeated_action_trajectories=args.group_size-unique)
        groups.append(group)
        (args.output / 'groups.json').write_text(json.dumps(groups, indent=2))
        if args.require_distinct_groups and unique != args.group_size:
            raise AssertionError('Repeated group trajectory; inspect policy entropy and option activation')
    (args.output / 'collection.json').write_text(json.dumps(dict(g=proof, completed=len(results),
        groups=len(positions), group_size=args.group_size, model_sha256=weight_sha,
        manifest_source=provenance), indent=2))


if __name__ == '__main__':
    main()
