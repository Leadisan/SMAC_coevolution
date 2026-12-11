"""Torch-free Baneling option collection; only explicit non-dry calls launch SC2.

Every game owns a fresh shell/feature builder/recurrent state. Training records
whole episodes but controls only option windows, preserving recurrent warm-up.
Expert window demonstrations carry window_mask without pretending to be PPO.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rl_v4.paths import HERE, ROOT, configure_runtime, output_path
configure_runtime()

import numpy as np
from rl_v3.fm_runtime import legal_mask
from rl_v3.learning_extensions import terminal_hp_ratios
from rl_v4.training_signals import TrainingSignals, signal_metadata
from rl_v4.rollout import (assert_frozen_sources, default_manifest, manifest_slice,
                           sampling_plan, save_episode, sha256, source_fingerprint,
                           _stat_signature)

BEST_Z_EXPERT = 'z_v1:base=clean,fm=on,fm_len=48,fm_moves=1,fm_thr=10.0'


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('option_train', 'option_eval', 'window_bc_collect'),
                   default='option_train')
    p.add_argument('--race', choices=('zerg',), default='zerg')
    p.add_argument('--library', choices=('K0', 'K1'), default=None)
    p.add_argument('--schedule', type=Path, default=HERE/'schedules/p0_legacy_zerg.json')
    p.add_argument('--weights', type=Path, help='Schema-3 NumPy snapshot; required for K1')
    p.add_argument('--manifest', type=Path)
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--count', type=int, default=1)
    p.add_argument('--group-size', type=int, default=1)
    p.add_argument('--sample-seed', type=int, default=17)
    p.add_argument('--latent-z', type=int, default=0, help='Fixed latent during each whole episode')
    p.add_argument('--training-seed', type=int, default=0, help='RL replicate identity, distinct from SC2/action seed')
    p.add_argument('--require-ctde-state', action='store_true', help='Training only: require native global state capture')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--dry-run', action='store_true')
    return p


def _load_config(config):
    from rl_v4.zerg_option_shell import validate_schedule
    from rl_v4.numpy_inference import NumpyLatentPolicy
    if config.mode == 'option_eval' and getattr(config, 'require_ctde_state', False):
        raise ValueError('option_eval cannot request global state')
    library = config.library or ('K1' if config.mode == 'option_train' else 'K0')
    if config.mode == 'option_train' and library != 'K1':
        raise ValueError('option_train requires library K1')
    if config.mode == 'window_bc_collect' and library != 'K0':
        raise ValueError('window_bc_collect requires library K0')
    if config.mode == 'option_eval' and config.group_size != 1:
        raise ValueError('paired evaluation requires one deterministic trajectory per opening')
    if config.training_seed < 0:
        raise ValueError('training-seed must be nonnegative')
    schedule_path = config.schedule.expanduser().resolve()
    schedule_signature = _stat_signature(schedule_path)
    schedule = validate_schedule(json.loads(schedule_path.read_text()))
    schedule_file_hash = sha256(schedule_path)
    if _stat_signature(schedule_path) != schedule_signature:
        raise ValueError('schedule changed while loading')
    if config.mode == 'option_train':
        if schedule['post_handover']['apply_fm_during_option']:
            raise ValueError('PPO option_train cannot overwrite sampled actions with forward search')
        if schedule['termination']['allow_policy_handover']:
            raise ValueError('option_train requires fixed public termination; policy handover is evaluation-only')
    policy, weights_signature, model_hash = None, None, None
    if config.weights is not None:
        config.weights = config.weights.expanduser().resolve()
        weights_signature = _stat_signature(config.weights)
        model_hash = sha256(config.weights)
        policy = NumpyLatentPolicy.load(config.weights)
        if _stat_signature(config.weights) != weights_signature:
            raise ValueError('weights changed while loading')
        if policy.metadata['config'].get('race', 'protoss') != 'zerg':
            raise ValueError('bane_response requires a Zerg Schema-3 policy')
        if policy.num_latents:
            if not 0 <= config.latent_z < policy.num_latents:
                raise ValueError('latent-z outside checkpoint codebook')
        elif config.latent_z not in (-1, 0):
            raise ValueError('K=0 has no selectable latent')
    if library == 'K1' and policy is None:
        raise ValueError('K1 requires --weights')
    return library, schedule_path, schedule, schedule_signature, schedule_file_hash, policy, weights_signature, model_hash


def episode_metadata(team, manifest, position, config, plan, initial, result, hp, source):
    """One immutable identity record, written identically in NPZ and result.json."""
    row = manifest['episodes'][position]
    snapshot = config._source_snapshot
    refs = {key: source[key] for key in ('manifest_path', 'file_sha256', 'manifest_sha256')}
    refs.update(position=position, reference_path=str(config.output/'manifest_ref.json'))
    events = team.window_events
    policy = team.policy
    K = policy.num_latents if policy is not None else 0
    entry = events[0] if events else None
    metadata = dict(
        schema='rl-v4-option-episode-v1', race='zerg', mode='option_window',
        collection_mode=config.mode, purpose=config._purpose, outcome=result,
        library=config._library, library_sha256=config._library_hash,
        model_sha256=config._model_hash, schedule_obj=config._schedule,
        schedule_sha256=config._schedule_hash, schedule_source=str(config._schedule_path),
        schedule_file_sha256=config._schedule_file_hash,
        expert_arm=BEST_Z_EXPERT, expert_sha256=snapshot['expert_sha256'],
        expert_sources_manifest=str(config._source_manifest),
        source_sha256=snapshot['source_sha256'], source_fingerprint=str(config._source_manifest),
        manifest_sha256=manifest['sha256'], manifest_source=refs,
        scenario_sha256=row['sha256'], initial_state_sha256=initial,
        sc2_seed=row['sc2_seed'], opening_index=row['index'], panel=Path(source['manifest_path']).stem,
        sample_seed=plan['sample_seed'], training_seed=config.training_seed,
        group_id=plan['group_id'], group_member=plan['group_member'],
        num_latents=K, latent_policy=f'fixed:{config.latent_z}' if K else 'uniform',
        latent_window=0, initial_latent_z=config.latent_z if K else -1,
        sampling='categorical_temperature_1' if config.mode == 'option_train' else 'greedy',
        history_semantics='actual_only_no_expert_labels',
        opening_cell=team.opening_cell, episode_steps=len(team.records),
        window_events=events, active_windows=len(events),
        terminal_hp=hp, feature_provenance='decision_entry_public' if entry else 'no_option_entry',
        entry_step=entry['enter_step'] if entry else None,
        decision_entry_public=entry['entry_features'] if entry else None,
        entry_public_sha256=entry.get('entry_public_sha256') if entry else None,
        entry_prefix_sha256=entry.get('entry_prefix_sha256') if entry else None,
        actions_sha256=hashlib.sha256(np.stack([r['actions'] for r in team.records]).astype('<i8').tobytes()).hexdigest())
    metadata.update(signal_metadata(team.records, config._purpose))
    return metadata


def _trace_row(payload, team):
    row = team.records[-1]
    return dict(payload=payload, exec_action=row['actions'].tolist(),
                base_action=row['base_action'].tolist(),
                option_active=bool(row['option_active']),
                option_window_id=int(row['option_window_id']), option_step=int(row['option_step']),
                control_mask=row['control_mask'].tolist(), window_mask=row['window_mask'].tolist())


def _run_zerg(manifest, position, folder, policy, config, plan, source):
    """Native interface only; G-9 tests replace this function and never call it."""
    for path in (ROOT/'SMAC_skills/sc2_skill_adapter', ROOT/'SMAC_skills/skills'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    os.environ['SC2PATH'] = str(ROOT/'StarCraftII')
    for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy'):
        os.environ.pop(key, None)
    from absl import flags
    from bridge.config import public_brief
    from bridge.environment import ReplayableEnv, audit_unit_balance
    from bridge.policy import build_request
    from bridge.feedback import action_feedback
    from bridge.runner import initial_state_digest, outcome
    from rl_v4.zerg_option_shell import OptionTeam
    if not flags.FLAGS.is_parsed():
        flags.FLAGS(['rl_v4_option'])
    ep = manifest['episodes'][position]
    env_config = dict(manifest['env_args'], seed=ep['sc2_seed'], replay_dir=str(folder))
    random.seed(ep['sc2_seed'])
    np.random.seed(ep['sc2_seed'])
    team = OptionTeam(policy=policy, library=config._library, schedule=config._schedule,
                      sample_seed=plan['sample_seed'], greedy=config.mode != 'option_train',
                      latent_z=config.latent_z, window_bc=config.mode == 'window_bc_collect')
    signals = TrainingSignals(config._purpose, getattr(config, 'require_ctde_state', False))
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
        with gzip.open(folder/'public_trace.jsonl.gz', 'xt') as stream:
            for _ in range(int(env_config.get('episode_limit', 200)) + 1):
                signals.before_step(env)
                payload = build_request(env, native_data, 'local', 0, hp, previous, shield, feedback)
                actions = team.act(payload)
                if not np.array_equal(legal_mask(payload['state']), np.asarray(env.get_avail_actions(), bool)):
                    raise ValueError('public/native legal masks disagree')
                stream.write(json.dumps(_trace_row(payload, team), separators=(',', ':'))+'\n')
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
        payload = build_request(env, native_data, 'local', 0, hp, previous, shield, feedback)
        terminal = team.finish(payload, result == 'win')
        meta = episode_metadata(team, manifest, position, config, plan, initial, result,
                                terminal_hp_ratios(env.env), source)
        env.close()
        if process is not None and process.running:
            process.close()
        if process is None or process.running:
            raise RuntimeError('SC2 native process was not closed')
        meta['native_process_closed'] = True
        save_episode(folder/'episode.npz', team, meta, terminal)
        (folder/'result.json').write_text(json.dumps(meta, indent=2, sort_keys=True)+'\n')
        return meta
    finally:
        if env is not None:
            env.close()
        if process is not None and process.running:
            process.close()


def collect(config):
    destination = output_path(config.output)
    config.output = destination
    (library, schedule_path, schedule, schedule_sig, schedule_file_hash,
     policy, weights_sig, model_hash) = _load_config(config)
    purpose = 'evaluation' if config.mode == 'option_eval' else 'training'
    path = config.manifest or default_manifest('zerg')
    manifest, positions, source = manifest_slice(path, 'zerg', config.start, config.count, purpose)
    source_path = Path(source['manifest_path'])
    manifest_sig = _stat_signature(source_path)
    K = policy.num_latents if policy is not None else 0
    plan = sampling_plan(manifest['episodes'], positions, config.group_size, config.sample_seed,
                         K, f'fixed:{config.latent_z}' if K else 'uniform', 0)
    # Source provenance is useful even for dry-run validation; no native imports.
    snapshot = source_fingerprint('zerg', BEST_Z_EXPERT)
    assert_frozen_sources(snapshot)
    model_hash = model_hash or snapshot['expert_sha256']
    shell_hash = snapshot['files'][str((HERE/'zerg_option_shell.py').relative_to(ROOT))]
    library_hash = canonical_hash(dict(library=library, expert_sha256=snapshot['expert_sha256'],
                                      neural_sha256=model_hash if library == 'K1' else None,
                                      shell_sha256=shell_hash))
    config._library, config._schedule, config._purpose = library, schedule, purpose
    config._schedule_path, config._schedule_file_hash = schedule_path, schedule_file_hash
    config._schedule_hash, config._library_hash, config._model_hash = canonical_hash(schedule), library_hash, model_hash
    config._source_snapshot, config._source_manifest = snapshot, destination/'source_fingerprint.json'
    header = dict(schema='rl-v4-option-collection-v1', race='zerg', mode='option_window',
                  collection_mode=config.mode, library=library, library_sha256=library_hash,
                  schedule_obj=schedule, schedule_sha256=config._schedule_hash,
                  model_sha256=model_hash, source_sha256=snapshot['source_sha256'],
                  source_fingerprint=str(config._source_manifest), expert_arm=BEST_Z_EXPERT,
                  expert_sha256=snapshot['expert_sha256'], training_seed=config.training_seed,
                  manifest=source, requested_games=len(plan), purpose=purpose,
                  num_latents=K, greedy=config.mode != 'option_train')
    if config.dry_run:
        return dict(header, dry_run=True, native_games=0, gpu_updates=0, sampling_plan=plan)
    destination.mkdir(parents=True, exist_ok=False)
    (destination/'manifest_ref.json').write_text(json.dumps(source, indent=2)+'\n')
    config._source_manifest.write_text(json.dumps(snapshot, indent=2, sort_keys=True)+'\n')
    records, initial_by_group = [], {}
    for item in plan:
        assert_frozen_sources(snapshot)
        if _stat_signature(schedule_path) != schedule_sig:
            raise ValueError('frozen schedule changed during collection')
        if _stat_signature(source_path) != manifest_sig:
            raise ValueError('manifest changed during collection')
        if config.weights is not None and _stat_signature(config.weights) != weights_sig:
            raise ValueError('frozen behavior weights changed during collection')
        folder = destination/f"{item['position']:05d}_{item['group_member']:03d}"
        folder.mkdir()
        row = _run_zerg(manifest, item['position'], folder, policy, config, item, source)
        initial = initial_by_group.setdefault(item['group_id'], row['initial_state_sha256'])
        if initial != row['initial_state_sha256']:
            raise ValueError('group members did not reproduce the same initial state')
        records.append(row)
        (destination/'collection.json').write_text(json.dumps(dict(header, completed=len(records), episodes=records),
                                                             indent=2, sort_keys=True)+'\n')
    return dict(header, completed=len(records), native_games=len(records), episodes=records,
                raw_win_rate=float(np.mean([row['outcome'] == 'win' for row in records])))


def main(args=None):
    result = collect(build_parser().parse_args(args))
    print(json.dumps(result, sort_keys=True))
    return result


if __name__ == '__main__':
    def stop(signum, _frame):
        raise KeyboardInterrupt('termination signal '+str(signum))
    signal.signal(signal.SIGTERM, stop)
    main()
