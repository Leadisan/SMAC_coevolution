"""Explicit native collection for Latent-PPO/PPO+RND; imports never launch SC2.

--dry-run validates weights, panel admission and the complete sampling schedule
without importing the environment runner or opening an SC2 process. Native
collection is an execution interface for the next executor, not a G-7 test.
"""
import argparse
from copy import deepcopy
from functools import lru_cache
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rl_v4.paths import HERE, ROOT, STUDY, configure_runtime, output_path
configure_runtime()

import numpy as np
from rl_v3.features import FeatureBuilder as ProtossFeatures
from rl_v3.fm_runtime import legal_mask
from rl_v3.learning_extensions import terminal_hp_ratios
from rl_v4.training_signals import TrainingSignals, signal_metadata

BEST_Z_EXPERT = 'z_v1:base=clean,fm=on,fm_len=48,fm_moves=1,fm_thr=10.0'


def resolve_mode(race, mode=None):
    mode = mode or ('combat_after_muster' if race == 'protoss' else 'full_team')
    if mode not in ('full_team', 'combat_after_muster', 'expert_combat_collect'):
        raise ValueError('unsupported collection mode')
    if mode == 'expert_combat_collect' and race != 'zerg':
        raise ValueError('expert_combat_collect is the frozen Zerg combat teacher interface')
    return mode


def zerg_public_phase(expert, proposal):
    """CleanZergBase owns muster state; FM can rename the returned combat tag."""
    clean = getattr(expert, 'base_pol', None)
    if clean is not None and hasattr(clean, 'assembled'):
        return 'combat' if clean.assembled else 'muster'
    # Explicit CPU/external adapter injection; an ambiguous expert is rejected.
    phase = getattr(expert, 'telemetry', {}).get('phase')
    if phase in ('z_muster', 'muster'):
        return 'muster'
    if phase in ('z_combat', 'combat', 'z_search'):
        return 'combat'
    if isinstance(proposal, tuple) and len(proposal) > 1:
        if proposal[1] == 'z_muster':
            return 'muster'
        if str(proposal[1]).startswith(('z_', 'zfm_')) or proposal[1] == 'end':
            return 'combat'
    raise ValueError('Zerg combat collection requires an explicit public muster/combat phase')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _stat_signature(path):
    stat = Path(path).stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


@lru_cache(maxsize=None)
def source_fingerprint(race, expert):
    """Hash immutable source artifacts once per worker process/configuration.

    Subsequent games reuse this snapshot, not a recursive scan/hash. Cheap stat
    signatures reject in-process edits of the snapshotted files. Fresh policy
    instances and their reset state are still created for each native game.
    """
    if race == 'zerg':
        from zerg_rl.rollout import expert_fingerprint
        expert_hash, files = expert_fingerprint(expert)
        frozen = dict(expert_arm=expert, expert_sha256=expert_hash)
    elif race == 'protoss':
        from rl_v3.baseline import ARM_PATH, verify_g
        verified = verify_g()
        files = dict(json.loads(ARM_PATH.read_text())['sources'])
        files[str(ARM_PATH.relative_to(ROOT))] = verified['arm_sha256']
        frozen = dict(g_arm_sha256=verified['arm_sha256'], variant=verified['variant'])
    else:
        raise ValueError('unsupported race')
    files = dict(files)
    files.update({str(path.relative_to(ROOT)): sha256(path) for path in sorted(HERE.glob('*.py'))})
    signatures = {name: _stat_signature(ROOT/name) for name in files}
    source_hash = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return dict(race=race, **frozen, source_sha256=source_hash, files=files,
                stat_signatures=signatures)


def assert_frozen_sources(snapshot):
    for name, expected in snapshot['stat_signatures'].items():
        if _stat_signature(ROOT/name) != expected:
            raise ValueError('source artifact changed during this worker process: ' + name)


class LatentScheduler:
    """A team-level variable, persistent across muster and the combat window.

    The first z is selected before recurrent warm-up. Window counters advance
    only on controlled combat decisions, not during Protoss muster. Changing z
    does not reset the recurrent memories: replay sees the same latent history.
    """
    def __init__(self, num_latents=0, policy='uniform', seed=0, group_member=0, window=0):
        if type(num_latents) is not int or num_latents < 0:
            raise ValueError('num_latents must be a nonnegative integer')
        if type(window) is not int or window < 0 or type(group_member) is not int or group_member < 0:
            raise ValueError('window and group_member must be nonnegative integers')
        if type(seed) is not int or seed < 0:
            raise ValueError('latent seed must be nonnegative')
        self.num_latents, self.policy, self.window = num_latents, policy, window
        self.member, self.elapsed = group_member, 0
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 0x4C4154]))
        self.fixed = None
        if policy.startswith('fixed:'):
            text = policy.partition(':')[2]
            if not text.isdecimal():
                raise ValueError('expected fixed:k with an integer k')
            self.fixed = int(text)
            if not 0 <= self.fixed < num_latents:
                raise ValueError('fixed latent outside model range')
        elif policy not in ('uniform', 'round_robin'):
            raise ValueError('latent-policy must be uniform, round_robin or fixed:k')
        self.current = (-1 if num_latents == 0 else self.fixed if self.fixed is not None else
                        group_member % num_latents if policy == 'round_robin' else
                        int(self.rng.integers(num_latents)))

    def before_decision(self, active):
        if active:
            if self.window and self.elapsed and self.elapsed % self.window == 0 and self.num_latents:
                if self.policy == 'uniform':
                    self.current = int(self.rng.integers(self.num_latents))
                elif self.policy == 'round_robin':
                    self.current = (self.current + 1) % self.num_latents
            self.elapsed += 1
        return self.current


def sampling_plan(episodes, positions, group_size, sample_seed, num_latents,
                  latent_policy='uniform', latent_window=0):
    """Position-independent streams keep worker slicing reproducible."""
    if type(group_size) is not int or group_size < 1 or type(sample_seed) is not int or sample_seed < 0:
        raise ValueError('positive group-size and nonnegative sample-seed required')
    plan = []
    for position in positions:
        if type(position) is not int or not 0 <= position < len(episodes):
            raise ValueError('sampling position outside source manifest')
        row = episodes[position]
        for member in range(group_size):
            sample = int(np.random.SeedSequence([sample_seed, int(row['sc2_seed']), member])
                         .generate_state(1, dtype=np.uint64)[0])
            latent_index = position * group_size + member
            scheduler = LatentScheduler(num_latents, latent_policy, sample, latent_index, latent_window)
            plan.append(dict(position=position, episode_index=row['index'], sc2_seed=row['sc2_seed'],
                             scenario_sha256=row['sha256'], group_id=position, group_member=member,
                             sample_seed=sample, initial_latent_z=scheduler.current,
                             latent_round_robin_index=latent_index))
    return plan


def masked_probabilities(logits, legal):
    """Float64 normalization matches double-precision replay log probabilities."""
    logits, legal = np.asarray(logits, np.float64), np.asarray(legal, bool)
    if logits.shape != (5, 11) or legal.shape != logits.shape or not legal.any(-1).all():
        raise ValueError('expected nonempty [5,11] legal distributions')
    if not np.isfinite(logits[legal]).all():
        raise ValueError('nonfinite legal logit')
    selected = np.where(legal, logits, -np.inf)
    mass = np.exp(selected - selected.max(-1, keepdims=True))
    return mass / mass.sum(-1, keepdims=True)


class LearningTeam:
    """Shared collector with legal public features and actual-action history.

    Injecting a baseline is useful for CPU tests. Native Protoss defaults to a
    fresh FrozenG per game; Zerg receives a fresh make_policy expert per game.
    """
    def __init__(self, policy, race='protoss', sample_seed=0, greedy=False,
                 latent_policy='uniform', latent_window=0, group_member=0, baseline=None,
                 latent_index=None, mode=None):
        if race not in ('protoss', 'zerg'):
            raise ValueError('unsupported race')
        if policy.metadata['config'].get('race', 'protoss') != race:
            raise ValueError('checkpoint race does not match requested environment')
        self.race, self.policy, self.greedy = race, policy, bool(greedy)
        self.mode = resolve_mode(race, mode)
        self.expert_collect = self.mode == 'expert_combat_collect'
        self.actual_history_only = race == 'zerg' and self.mode != 'full_team'
        self.rng = np.random.default_rng(sample_seed)
        self.scheduler = LatentScheduler(policy.num_latents, latent_policy, sample_seed,
                                         group_member if latent_index is None else latent_index, latent_window)
        if race == 'protoss':
            self.builder = ProtossFeatures()
            if baseline is None:
                from rl_v3.baseline import FrozenG, assert_clean_g
                baseline = FrozenG()
                assert_clean_g(baseline)
        else:
            from zerg_rl.features import FeatureBuilder
            self.builder = FeatureBuilder()
            if baseline is None:
                raise ValueError('Zerg collection requires a fresh expert')
        self.baseline, self.records = baseline, []
        self.hidden, self.critic_hidden = None, None
        immediate = self.mode == 'full_team'
        self.combat_started, self.combat_start_step = immediate, 0 if immediate else None
        self.telemetry = {}
        self.decision_entry = None

    def act(self, payload, base_actions=None):
        proposal = (self.baseline.act(payload, base_actions) if self.race == 'protoss' else
                    self.baseline.act(payload['state'], base_actions))
        base = np.asarray(proposal[0] if isinstance(proposal, tuple) else proposal, np.int64)
        phase = (getattr(self.baseline, 'telemetry', {}).get('phase', '') if self.race == 'protoss' else
                 'combat' if self.mode == 'full_team' else zerg_public_phase(self.baseline, proposal))
        if phase not in ('start', 'muster', 'combat'):
            raise ValueError('frozen G must expose its public start/muster/combat phase')
        if phase == 'combat' and not self.combat_started:
            self.combat_started, self.combat_start_step = True, len(self.records)
        latent = self.scheduler.before_decision(self.combat_started)
        placeholder = legal_mask(payload['state']).argmax(-1).astype(np.int64) if self.actual_history_only else base
        feat = self.builder.build(payload, placeholder)
        feat['latent_z'] = np.int64(latent)
        if self.combat_started and self.decision_entry is None:
            from rl_v4.diagnostics import public_router_features
            self.decision_entry = public_router_features(feat, entry_step=len(self.records))
            prefix = np.asarray([row['actions'] for row in self.records], dtype='<i8').reshape(-1, 5)
            self.decision_entry['entry_prefix_sha256'] = hashlib.sha256(prefix.tobytes()).hexdigest()
        batch = {key: np.asarray(value)[None] for key, value in feat.items()}
        output = self.policy.step(batch, self.hidden, critic_hidden=self.critic_hidden)
        self.hidden, self.critic_hidden = output['final_hidden'], output['final_critic_hidden']
        combat_scope = feat['alive'].copy() & self.combat_started
        control = combat_scope & (not self.expert_collect)
        actions = base.copy()
        probability = masked_probabilities(output['logits'][0], feat['legal'])
        logp = np.float64(0.)
        for i in np.flatnonzero(control):
            actions[i] = probability[i].argmax() if self.greedy else self.rng.choice(11, p=probability[i])
            logp += np.log(probability[i, actions[i]])
        if (not np.take_along_axis(feat['legal'], actions[:, None], -1).all()
                or np.any(actions[~feat['alive']] != 0)):
            raise ValueError('illegal final primitive action')
        if not np.array_equal(actions[~control], base[~control]):
            raise AssertionError('muster must execute G exactly')
        # Behavior probabilities describe actual draws, not unused suggestions.
        behavior = np.eye(11, dtype=np.float64)[base]
        behavior[control] = probability[control]
        if self.actual_history_only:
            obs, _ = self.builder._pending
            self.builder._pending = obs, actions.copy()
        self.builder.commit(actions)
        record = {key: np.array(value, copy=True) for key, value in feat.items()}
        record.update(actions=actions, base_action=base.copy(), control_mask=control,
                      effective_legal=feat['legal'].copy(), behavior_probabilities=behavior,
                      old_log_prob=np.float64(logp), old_values=np.float32(output['values'][0]),
                      rewards=np.float32(0.), terminated=np.bool_(False), truncated=np.bool_(False),
                      termination_action=np.int64(0), termination_mask=np.bool_(False),
                      g_phase=np.asarray(phase), combat_started=np.bool_(self.combat_started))
        self.records.append(record)
        if self.actual_history_only:
            record['expert_phase'] = np.asarray('z_muster' if phase == 'muster' else 'z_combat')
            record['expert_policy_tag'] = np.asarray(proposal[1] if isinstance(proposal, tuple) else phase)
        if self.expert_collect:
            record['window_mask'] = combat_scope.copy()
        self.telemetry = dict(g_phase=phase, combat_started=self.combat_started, latent_z=int(latent),
                              base_action=base.tolist(), exec_action=actions.tolist())
        return actions.tolist()

    def finish(self, payload, won):
        if not self.records:
            raise ValueError('cannot finish an empty episode')
        self.records[-1]['terminated'] = np.bool_(True)
        self.records[-1]['rewards'] = np.float32(bool(won))
        placeholder = legal_mask(payload['state']).argmax(-1).astype(np.int64)
        return self.builder.build(payload, placeholder)


def save_episode(path, team, metadata, terminal):
    destination = output_path(path)
    if destination.exists():
        raise FileExistsError(destination)
    if not team.records or not team.records[-1]['terminated']:
        raise ValueError('G-7 collector emits complete episodes only')
    signals = signal_metadata(team.records, metadata.get('purpose'))
    if signals['has_ctde_state'] or signals['has_native_rewards']:
        metadata = dict(metadata, **signals)
    data = {key: np.stack([r[key] for r in team.records]) for key in team.records[0]}
    data.update(metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
                model_sha256=np.asarray(metadata['model_sha256']), bootstrap_value=np.float32(0.))
    for key in ('outcomes', 'prev_base_action', 'prev_exec_action'):
        data['terminal_' + key] = terminal[key]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('xb') as stream:
        np.savez_compressed(stream, **data)


def manifest_slice(path, race='protoss', start=0, count=1, purpose='training'):
    """Read-only upstream manifest validation plus both sealed-panel guards."""
    if race not in ('protoss', 'zerg') or purpose not in ('training', 'evaluation'):
        raise ValueError('invalid race/purpose')
    source = Path(path).expanduser().resolve()
    raw = source.read_bytes()
    manifest = json.loads(raw)
    bridge = ROOT / 'SMAC_skills/sc2_skill_adapter'
    if str(bridge) not in sys.path:
        sys.path.insert(0, str(bridge))
    from bridge.scenarios import validate_manifest
    validate_manifest(manifest)
    args = manifest['env_args']
    cap = args['capability_config']
    if args['map_name'] != '10gen_' + race or (cap['n_units'], cap['n_enemies']) != (5, 5):
        raise ValueError('manifest race/size must match requested 5v5 environment')
    records = manifest['episodes']
    for key in ('index', 'sc2_seed'):
        values = [r.get(key) for r in records]
        if any(type(x) is not int or x < 0 for x in values) or len(set(values)) != len(values):
            raise ValueError('manifest must have unique nonnegative ' + key)
    if type(start) is not int or type(count) is not int or start < 0 or count < 1 or start + count > len(records):
        raise ValueError('invalid --start/--count manifest interval')
    positions = list(range(start, start + count))
    if purpose == 'training':
        from rl_v4.data import assert_development_source
        for i in positions:
            ep = records[i]
            assert_development_source(source, source.stem, ep['sc2_seed'], ep['sha256'])
            if race == 'zerg':
                from rl_v4.admission import assert_training_opening
                assert_training_opening(source, ep['sc2_seed'], ep['sha256'])
    provenance = dict(path=str(source), manifest_path=str(source), file_sha256=hashlib.sha256(raw).hexdigest(),
                      manifest_sha256=manifest['sha256'], start=start, count=count, positions=positions,
                      sampled_openings=[dict(position=i, index=records[i]['index'],
                                             sc2_seed=records[i]['sc2_seed'], sha256=records[i]['sha256'])
                                        for i in positions])
    return manifest, positions, provenance


def _metadata(team, manifest, position, model_hash, config, plan, initial, result, hp, source):
    ep = manifest['episodes'][position]
    # A game references the collection-level slice; do not repeat the complete
    # slice identity list in every game and growing collection summary.
    source_ref = {key: source[key] for key in ('path', 'manifest_path', 'file_sha256', 'manifest_sha256')}
    source_ref.update(position=position, reference_path=str(Path(config.output)/'manifest_ref.json'))
    data = dict(schema='rl-v4-episode-v1', algorithm='Latent-PPO' if team.policy.num_latents else 'PPO',
                race=team.race, purpose=config.purpose, mode=team.mode, outcome=result,
                model_sha256=model_hash, sampling='greedy' if config.greedy else 'categorical_temperature_1',
                scenario_sha256=ep['sha256'], initial_state_sha256=initial, sc2_seed=ep['sc2_seed'],
                manifest_sha256=manifest['sha256'], manifest_source=source_ref,
                sample_seed=plan['sample_seed'], group_id=plan['group_id'], group_member=plan['group_member'],
                num_latents=team.policy.num_latents, latent_policy=config.latent_policy,
                latent_window=config.latent_window, initial_latent_z=plan['initial_latent_z'],
                combat_start_step=team.combat_start_step, episode_steps=len(team.records),
                terminal_hp=hp,
                actions_sha256=hashlib.sha256(np.stack([r['actions'] for r in team.records]).astype('<i8').tobytes()).hexdigest())
    # These are pre-action routing inputs. A never-triggered combat has no valid
    # entry example; it must not be filled with terminal observations.
    data.update(team.decision_entry or dict(decision_entry_public=None, entry_step=None,
                                            entry_public_sha256=None, entry_prefix_sha256=None,
                                            feature_provenance='no_combat_entry'))
    if hasattr(config, '_source_snapshot'):
        data.update(source_sha256=config._source_snapshot['source_sha256'],
                    source_fingerprint=str(config._source_manifest))
    if team.race == 'protoss':
        from rl_v3.baseline import G_ARM_SHA256
        data['g_arm_sha256'] = G_ARM_SHA256
    data.update(signal_metadata(team.records, config.purpose))
    if getattr(team, 'expert_collect', False):
        data.update(collection_mode='expert_combat_collect', sampling='expert',
                    history_semantics='actual_only_no_expert_labels')
    elif getattr(team, 'actual_history_only', False):
        data['history_semantics'] = 'actual_only_no_expert_labels'
    return data


def _trace_row(payload, team):
    row = team.records[-1]
    return dict(payload=payload, base_action=row['base_action'].tolist(), exec_action=row['actions'].tolist(),
                latent_z=int(row['latent_z']), g_phase=str(row['g_phase']), combat_started=bool(row['combat_started']))


def _run_protoss(manifest, position, folder, policy, model_hash, config, plan, source):
    # Reuse the original native bridge, not its policy globals or output files.
    from rl_v3.rollout import native_runtime
    TeamMatch, contract_path, make_policy, _, _ = native_runtime(folder.parent)
    scenario = manifest['episodes'][position]
    team = LearningTeam(policy, 'protoss', plan['sample_seed'], config.greedy,
                        config.latent_policy, config.latent_window, plan['group_member'],
                        latent_index=plan['latent_round_robin_index'], mode=getattr(config, 'mode', None))
    signals = TrainingSignals(config.purpose, getattr(config, 'require_ctde_state', False))
    match, process = None, None
    try:
        match = TeamMatch(scenario, manifest['env_args'], folder, json.loads(contract_path.read_text()),
                          make_policy('K1'), plan='injured', rng_seed=scenario['sc2_seed'])
        match.team = team
        process = match.env.env._sc2_proc
        with gzip.open(folder / 'public_trace.jsonl.gz', 'xt') as stream:
            while not match.done:
                payload = deepcopy(match.payload)
                signals.before_step(match.env)
                row, _ = match.step()
                if config.purpose == 'training':
                    signals.after_step(team.records[-1], row['reward_env'])
                if row['observation_errors']:
                    raise ValueError('native action error: ' + str(row['observation_errors']))
                stream.write(json.dumps(_trace_row(payload, team), separators=(',', ':')) + '\n')
        episode = match.finish(folder / 'episode.SC2Replay')
        if not episode['complete'] or not episode['balance_audit']['passed']:
            raise ValueError('native episode did not complete cleanly')
        final = team.finish(match.payload, episode['outcome'] == 'win')
        hp = terminal_hp_ratios(match.env.env)
        meta = _metadata(team, manifest, position, model_hash, config, plan,
                         match.initial_state_sha256, episode['outcome'], hp, source)
        match.close()
        if process is not None and process.running:
            process.close()
        if process is None or process.running:
            raise RuntimeError('SC2 native process was not closed')
        meta['native_process_closed'] = True
        save_episode(folder / 'episode.npz', team, meta, final)
        (folder / 'result.json').write_text(json.dumps(meta, indent=2) + '\n')
        return meta
    finally:
        if match is not None:
            match.close()
        if process is not None and process.running:
            process.close()


def _run_zerg(manifest, position, folder, policy, model_hash, config, plan, source):
    # All native imports stay behind this explicit collection call.
    for path in (ROOT / 'SMAC_skills/sc2_skill_adapter', ROOT / 'SMAC_skills/skills',
                 ROOT / 'artifacts/tz90_20261129'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    os.environ['SC2PATH'] = str(ROOT / 'StarCraftII')
    for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy'):
        os.environ.pop(key, None)
    from absl import flags
    from bridge.config import public_brief
    from bridge.environment import ReplayableEnv, audit_unit_balance
    from bridge.policy import build_request
    from bridge.feedback import action_feedback
    from bridge.runner import initial_state_digest, outcome
    from bridge.skill_runtime import load_manager, manager_configuration
    from artifacts.tz90_20261129.policies import make_policy
    if not flags.FLAGS.is_parsed():
        flags.FLAGS(['rl_v4'])
    ep = manifest['episodes'][position]
    env_config = dict(manifest['env_args'], seed=ep['sc2_seed'], replay_dir=str(folder))
    random.seed(ep['sc2_seed'])
    np.random.seed(ep['sc2_seed'])
    expert = make_policy('zerg', config.expert)
    fingerprint = config._source_snapshot
    expert_hash = fingerprint['expert_sha256']
    team = LearningTeam(policy, 'zerg', plan['sample_seed'], config.greedy,
                        config.latent_policy, config.latent_window, plan['group_member'], expert,
                        latent_index=plan['latent_round_robin_index'], mode=getattr(config, 'mode', None))
    signals = TrainingSignals(config.purpose, getattr(config, 'require_ctde_state', False))
    manager = None
    if getattr(expert, 'needs_base', False):
        params = manager_configuration(argparse.Namespace(race_profile='zerg'))
        manager = load_manager('current')(**params['manager_kwargs'])
        manager.reset()
    env, process = None, None
    try:
        env = ReplayableEnv(env_config)
        env.reset_record(ep)
        process = env.env._sc2_proc
        env.env.scenario_brief = public_brief(env_config)
        native_data = env._controller.data()
        if not audit_unit_balance(env, native_data)['passed']:
            raise ValueError('native unit statistics mismatch')
        initial = initial_state_digest(env)
        hp, shield, previous, feedback = {}, {}, {}, None
        with gzip.open(folder / 'public_trace.jsonl.gz', 'xt') as stream:
            for _ in range(int(env_config.get('episode_limit', 200)) + 1):
                signals.before_step(env)
                payload = build_request(env, native_data, 'local', 0, hp, previous, shield, feedback)
                base = None
                if manager is not None:
                    if not manager.active:
                        manager.select('adaptive_focus_fire', posture='balanced')
                    base, _ = manager.step(payload, 5)
                actions = team.act(payload, base)
                if not np.array_equal(legal_mask(payload['state']), np.asarray(env.get_avail_actions(), bool)):
                    raise ValueError('public/native legal masks disagree')
                if manager is not None:
                    manager.commit_final_actions(actions)
                stream.write(json.dumps(_trace_row(payload, team), separators=(',', ':')) + '\n')
                hp = {u.tag: u.health for u in env.agents.values()}
                shield = {u.tag: u.shield for u in env.agents.values()}
                previous = {f'u{i}': str(a) for i, a in enumerate(actions)}
                native_reward, done, info = env.step(actions)
                signals.after_step(team.records[-1], native_reward)
                feedback = action_feedback(env, payload['state']['game_loop'])
                if feedback['unmatched_observation_errors'] or any(x['observation_errors'] for x in feedback['actors'].values()):
                    raise ValueError('native action error')
                if done:
                    break
            else:
                raise RuntimeError('environment exceeded episode limit')
        result = outcome(info, env)
        terminal_payload = build_request(env, native_data, 'local', 0, hp, previous, shield, feedback)
        final = team.finish(terminal_payload, result == 'win')
        meta = _metadata(team, manifest, position, model_hash, config, plan, initial, result,
                         terminal_hp_ratios(env.env), source)
        meta.update(expert_arm=config.expert, expert_sha256=expert_hash,
                    expert_sources_manifest=str(config._source_manifest),
                    source_sha256=fingerprint['source_sha256'])
        env.close()
        if process is not None and process.running:
            process.close()
        if process is None or process.running:
            raise RuntimeError('SC2 native process was not closed')
        meta['native_process_closed'] = True
        save_episode(folder / 'episode.npz', team, meta, final)
        (folder / 'result.json').write_text(json.dumps(meta, indent=2) + '\n')
        return meta
    finally:
        if env is not None:
            env.close()
        if process is not None and process.running:
            process.close()


def default_manifest(race):
    return (STUDY / 'trials/manifests/dev1.json' if race == 'protoss' else
            ROOT / 'artifacts/tz90_20261129/manifests/z_dev.json')


def build_parser(description=__doc__, purpose='training'):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--race', choices=('protoss', 'zerg'), default='protoss')
    parser.add_argument('--mode', choices=('full_team', 'combat_after_muster', 'expert_combat_collect'),
                        default=None, help='Default: Protoss combat_after_muster, Zerg full_team')
    parser.add_argument('--manifest', type=Path, help='Defaults to the existing race development manifest')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--count', type=int, default=1)
    parser.add_argument('--group-size', type=int, default=1)
    parser.add_argument('--sample-seed', type=int, default=17)
    parser.add_argument('--greedy', action='store_true', default=purpose == 'evaluation')
    parser.add_argument('--weights', type=Path, required=True, help='Frozen .npz export')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--latent-policy', default='uniform', help='uniform | round_robin | fixed:k')
    parser.add_argument('--latent-window', type=int, default=0, help='0: fixed for combat; W: resample every W controlled beats')
    parser.add_argument('--expert', default='z_v2:base=hybrid_open,fm=on',
                        help='Legacy full_team expert; new Zerg combat modes fix BEST_Z_EXPERT')
    parser.add_argument('--purpose', choices=('training', 'evaluation'), default=purpose)
    parser.add_argument('--require-ctde-state', action='store_true',
                        help='Training only: reject an environment without get_state instead of safely skipping it')
    parser.add_argument('--dry-run', action='store_true')
    return parser


def collect(config):
    from rl_v4.numpy_inference import NumpyLatentPolicy
    config.mode = resolve_mode(config.race, getattr(config, 'mode', None))
    if config.purpose == 'evaluation' and getattr(config, 'require_ctde_state', False):
        raise ValueError('evaluation cannot request global state')
    if config.mode == 'expert_combat_collect' and config.purpose != 'training':
        raise ValueError('expert_combat_collect is a training demonstration mode')
    if config.race == 'zerg' and config.mode != 'full_team':
        config.expert = BEST_Z_EXPERT
    destination = output_path(config.output)
    weights = Path(config.weights).expanduser().resolve()
    weights_signature = _stat_signature(weights)
    digest = sha256(weights)
    policy = NumpyLatentPolicy.load(weights)
    if _stat_signature(weights) != weights_signature:
        raise ValueError('weights changed during loading')
    if policy.metadata['config'].get('race', 'protoss') != config.race:
        raise ValueError('checkpoint race mismatch')
    path = config.manifest or default_manifest(config.race)
    manifest, positions, source = manifest_slice(path, config.race, config.start, config.count, config.purpose)
    plan = sampling_plan(manifest['episodes'], positions, config.group_size, config.sample_seed,
                         policy.num_latents, config.latent_policy, config.latent_window)
    header = dict(race=config.race, mode=config.mode,
                  model_sha256=digest, manifest=source, requested_games=len(plan), num_latents=policy.num_latents,
                  latent_policy=config.latent_policy, latent_window=config.latent_window,
                  greedy=config.greedy, purpose=config.purpose)
    if config.dry_run:
        return dict(header, dry_run=True, native_games=0, gpu_updates=0, sampling_plan=plan)
    # Read-only source hashing happens once here, never inside an episode.
    snapshot = source_fingerprint(config.race, config.expert)
    assert_frozen_sources(snapshot)
    config._source_snapshot = snapshot
    config._source_manifest = destination/'source_fingerprint.json'
    destination.mkdir(parents=True, exist_ok=False)
    # Large shared manifests remain immutable at their original path. A slice
    # stores only its content hash and the identities actually requested.
    (destination / 'manifest_ref.json').write_text(json.dumps(source, indent=2) + '\n')
    config._source_manifest.write_text(json.dumps(snapshot, indent=2) + '\n')
    header.update(source_sha256=snapshot['source_sha256'], source_fingerprint=str(config._source_manifest))
    records, group_initial = [], {}
    for item in plan:
        if _stat_signature(weights) != weights_signature:
            raise ValueError('frozen behavior checkpoint changed during collection')
        assert_frozen_sources(snapshot)
        folder = destination / f"{item['position']:05d}_{item['group_member']:03d}"
        folder.mkdir()
        run = _run_protoss if config.race == 'protoss' else _run_zerg
        row = run(manifest, item['position'], folder, policy, digest, config, item, source)
        previous = group_initial.setdefault(item['group_id'], row['initial_state_sha256'])
        if previous != row['initial_state_sha256']:
            raise ValueError('group members did not reproduce the same native initial state')
        records.append(row)
        (destination / 'collection.json').write_text(json.dumps(dict(header, completed=len(records), episodes=records), indent=2) + '\n')
    return dict(header, completed=len(records), native_games=len(records), episodes=records,
                raw_win_rate=float(np.mean([r['outcome'] == 'win' for r in records])))


def main(args=None):
    config = build_parser().parse_args(args)
    result = collect(config)
    print(json.dumps(result, sort_keys=True))
    return result


if __name__ == '__main__':
    def stop(signum, _frame):
        raise KeyboardInterrupt('termination signal ' + str(signum))
    signal.signal(signal.SIGTERM, stop)
    main()
