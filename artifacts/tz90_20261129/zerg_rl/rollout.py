"""Explicit, bounded NumPy collection; expert, stochastic neural or MPC-hybrid.

Each invocation selects a manifest slice. A fresh expert/estimator/GRU and native
environment are created per game and closed in finally. No work runs on import.
Expert and hybrid data can train BC; only stochastic full_team can train PPO.
"""
import argparse
import gzip
import hashlib
import json
import os
import random
from pathlib import Path
import signal
import sys

import numpy as np

from . import ROOT
from .features import FeatureBuilder
from .numpy_inference import NumpyPolicy
from rl_v3.fm_runtime import legal_mask, validate_actions
from rl_v3.hybrid_policy import HybridPolicy
from rl_v3.learning_extensions import terminal_hp_ratios
from rl_v3.paths import output_path

HERE = Path(__file__).resolve().parent
TZ = HERE.parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expert_fingerprint(arm):
    roots = (TZ/'zerg', ROOT/'artifacts/races_20261121/zerg', ROOT/'SMAC_skills/skills/current',
             ROOT/'artifacts/protoss95_glm_20261125/rl_v3')
    files = {p.resolve() for root in roots for p in root.glob('**/*')
             if p.is_file() and p.suffix in ('.py', '.cpp', '.hpp', '.so')
             and not any(k in p.parts for k in ('runs', 'test_artifacts', '__pycache__'))}
    entries = {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}
    digest = hashlib.sha256(json.dumps([arm, entries], sort_keys=True).encode()).hexdigest()
    return digest, entries


def manifest_slice(path, start=0, count=1, purpose='training'):
    from .data import assert_training_opening
    sys.path.insert(0, str(ROOT/'SMAC_skills/sc2_skill_adapter'))
    from bridge.scenarios import validate_manifest
    source = Path(path).resolve()
    data = json.loads(source.read_text())
    validate_manifest(data)
    cap = data['env_args']['capability_config']
    if data['env_args']['map_name'] != '10gen_zerg' or (cap['n_units'], cap['n_enemies']) != (5, 5):
        raise ValueError('expected Zerg 5v5 manifest')
    episodes = data['episodes']
    if start < 0 or count < 1 or start+count > len(episodes):
        raise ValueError('invalid manifest slice')
    for key in ('sc2_seed', 'index'):
        if len({e[key] for e in episodes}) != len(episodes):
            raise ValueError('duplicate opening identity')
    if purpose == 'training':
        for ep in episodes[start:start+count]:
            assert_training_opening(source, ep['sc2_seed'], ep['sha256'])
    return data, list(range(start, start+count))


class LearningTeam:
    def __init__(self, expert, policy=None, mode='expert', sample_seed=0, greedy=False, hybrid_cfg=None):
        if mode not in ('expert', 'full_team', 'hybrid') or (mode != 'expert' and policy is None):
            raise ValueError('invalid Zerg deployment')
        self.expert, self.policy, self.mode, self.greedy = expert, policy, mode, greedy
        self.builder, self.hidden, self.critic_hidden = FeatureBuilder(), None, None
        self.rng, self.records = np.random.default_rng(sample_seed), []
        self.hybrid = HybridPolicy(hybrid_cfg, race='zerg') if mode == 'hybrid' else None

    def act(self, payload, base=None):
        proposal = self.expert.act(payload['state'], base)
        base_action = np.asarray(proposal[0] if isinstance(proposal, tuple) else proposal, np.int64)
        feat = self.builder.build(payload, base_action)
        actions, control, logp, value = base_action.copy(), np.zeros(5, bool), 0., 0.
        if self.policy is not None:
            batch = {k: np.asarray(v)[None] for k, v in feat.items()}
            out = self.policy.step(batch, self.hidden, critic_hidden=self.critic_hidden)
            self.hidden, self.critic_hidden = out['final_hidden'], out['final_critic_hidden']
            value = float(out['values'][0])
            if self.mode == 'full_team':
                control = feat['alive'].copy()
                logits = np.asarray(out['logits'][0], np.float64)
                logits = np.where(feat['legal'], logits, -np.inf)
                probabilities = np.exp(logits-logits.max(-1, keepdims=True))
                probabilities /= probabilities.sum(-1, keepdims=True)
                for i in np.flatnonzero(control):
                    actions[i] = probabilities[i].argmax() if self.greedy else self.rng.choice(11, p=probabilities[i])
                    logp += float(np.log(probabilities[i, actions[i]]))
            elif self.mode == 'hybrid':
                actions = np.asarray(self.hybrid.choose(payload['state'], base_action, out['logits'][0]), np.int64)
        validate_actions(actions, feat['legal'])
        self.builder.commit(actions)
        record = {k: np.array(v, copy=True) for k, v in feat.items()}
        record.update(actions=actions, control_mask=control, effective_legal=feat['legal'].copy(),
                      old_log_prob=np.float32(logp), old_values=np.float32(value), rewards=np.float32(0.),
                      terminated=np.bool_(False), truncated=np.bool_(False), termination_action=np.int64(0),
                      termination_mask=np.bool_(False))
        self.records.append(record)
        return actions.tolist()

    def finish(self, payload, won):
        self.records[-1]['terminated'] = np.bool_(True)
        self.records[-1]['rewards'] = np.float32(won)
        placeholder = legal_mask(payload['state']).argmax(-1).astype(np.int64)
        return self.builder.build(payload, placeholder)


def save_episode(path, team, metadata, terminal):
    destination = output_path(path)
    if destination.exists():
        raise FileExistsError(destination)
    data = {k: np.stack([row[k] for row in team.records]) for k in team.records[0]}
    data.update(metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
                model_sha256=np.asarray(metadata['model_sha256']), bootstrap_value=np.float32(0.))
    for key in ('outcomes', 'prev_base_action', 'prev_exec_action'):
        data['terminal_'+key] = terminal[key]
    np.savez_compressed(destination, **data)


def run_episode(manifest, position, folder, expert_arm, weights=None, mode='expert', sample_seed=0,
                greedy=False, purpose='training', hybrid_cfg=None, fingerprint=None):
    # Native dependencies imported only when explicitly collecting.
    for path in (ROOT/'SMAC_skills/sc2_skill_adapter', ROOT/'SMAC_skills/skills', TZ):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    os.environ['SC2PATH'] = str(ROOT/'StarCraftII')
    for key in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy'):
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
        flags.FLAGS(['zerg_rl'])
    folder = output_path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    ep = manifest['episodes'][position]
    config = dict(manifest['env_args'], seed=ep['sc2_seed'], replay_dir=str(folder))
    random.seed(ep['sc2_seed'])
    np.random.seed(ep['sc2_seed'])
    expert = make_policy('zerg', expert_arm)
    model = NumpyPolicy.load(weights) if weights else None
    model_hash = sha(weights) if weights else ''
    expert_hash, sources = fingerprint or expert_fingerprint(expert_arm)
    team = LearningTeam(expert, model, mode, sample_seed, greedy, hybrid_cfg)
    manager = None
    if getattr(expert, 'needs_base', False):
        params = manager_configuration(argparse.Namespace(race_profile='zerg'))
        manager = load_manager('current')(**params['manager_kwargs'])
        manager.reset()
    env = ReplayableEnv(config)
    try:
        env.reset_record(ep)
        env.env.scenario_brief = public_brief(config)
        native_data = env._controller.data()
        if not audit_unit_balance(env, native_data)['passed']:
            raise ValueError('native unit statistics mismatch')
        initial = initial_state_digest(env)
        hp, shield, previous, feedback = {}, {}, {}, None
        with gzip.open(folder/'public_trace.jsonl.gz', 'wt') as stream:
            for _ in range(int(config.get('episode_limit', 200))+1):
                payload = build_request(env, native_data, 'local', 0, hp, previous, shield, feedback)
                base = None
                if manager is not None:
                    if not manager.active:
                        manager.select('adaptive_focus_fire', posture='balanced')
                    base, _ = manager.step(payload, 5)
                actions = team.act(payload, base)
                if not np.array_equal(legal_mask(payload['state']), np.asarray(env.get_avail_actions(), bool)):
                    raise ValueError('public/native masks differ')
                if manager is not None:
                    manager.commit_final_actions(actions)
                stream.write(json.dumps(dict(payload=payload, base_action=team.records[-1]['base_action'].tolist(),
                                             exec_action=actions), separators=(',', ':'))+'\n')
                hp = {u.tag:u.health for u in env.agents.values()}
                shield = {u.tag:u.shield for u in env.agents.values()}
                previous = {f'u{i}':str(a) for i,a in enumerate(actions)}
                _, done, info = env.step(actions)
                feedback = action_feedback(env, payload['state']['game_loop'])
                if feedback['unmatched_observation_errors'] or any(x['observation_errors'] for x in feedback['actors'].values()):
                    raise ValueError('native action error')
                if done:
                    break
            else:
                raise RuntimeError('environment exceeded episode bound')
        result = outcome(info, env)
        terminal_payload = build_request(env, native_data, 'local', 0, hp, previous, shield, feedback)
        terminal = team.finish(terminal_payload, result == 'win')
        metadata = dict(race='zerg', purpose=purpose, mode=mode, outcome=result, sample_seed=int(sample_seed),
                        scenario_sha256=ep['sha256'], initial_state_sha256=initial, sc2_seed=ep['sc2_seed'],
                        model_sha256=model_hash, expert_arm=expert_arm, expert_sha256=expert_hash,
                        expert_sources=sources, manifest_sha256=manifest['sha256'], steps=len(team.records),
                        sampling='categorical_temperature_1' if mode=='full_team' and not greedy else mode+'_greedy',
                        terminal_hp=terminal_hp_ratios(env.env), hybrid_cfg=hybrid_cfg,
                        actions_sha256=hashlib.sha256(np.stack([r['actions'] for r in team.records]).tobytes()).hexdigest())
        save_episode(folder/'episode.npz', team, metadata, terminal)
        (folder/'result.json').write_text(json.dumps(metadata, indent=2))
        return metadata
    finally:
        env.close()


def main(args=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--count', type=int, default=1)
    p.add_argument('--group-size', type=int, default=1)
    p.add_argument('--sample-seed', type=int, default=17)
    p.add_argument('--expert', default='z_v2:base=hybrid_open,fm=on')
    p.add_argument('--weights')
    p.add_argument('--mode', choices=('expert','full_team','hybrid'), default='expert')
    p.add_argument('--hybrid-cfg')
    p.add_argument('--greedy', action='store_true')
    p.add_argument('--purpose', choices=('training','evaluation'), default='training')
    p.add_argument('--output', required=True)
    cfg = p.parse_args(args)
    if (cfg.group_size < 1 or (cfg.mode != 'expert' and not cfg.weights)
            or (cfg.group_size>1 and (cfg.greedy or cfg.mode!='full_team'))):
        p.error('invalid grouping or missing model')
    manifest, positions = manifest_slice(cfg.manifest, cfg.start, cfg.count, cfg.purpose)
    folder = output_path(cfg.output)
    folder.mkdir(parents=True, exist_ok=False)
    fingerprint = expert_fingerprint(cfg.expert)
    records = []
    for position in positions:
        ep = manifest['episodes'][position]
        initial = None
        for member in range(cfg.group_size):
            sample = int(np.random.SeedSequence([cfg.sample_seed,ep['sc2_seed'],member]).generate_state(1)[0])
            row = run_episode(manifest, position, folder/f'{position:05d}_{member}', cfg.expert, cfg.weights,
                              cfg.mode, sample, cfg.greedy, cfg.purpose, cfg.hybrid_cfg, fingerprint)
            if initial is not None and initial != row['initial_state_sha256']:
                raise ValueError('group native initial states differ')
            initial = row['initial_state_sha256']
            records.append(row)
    summary = dict(completed=len(records), episodes=[{k:r[k] for k in ('sc2_seed','sample_seed','outcome','actions_sha256')} for r in records])
    (folder/'collection.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))
    return summary


if __name__ == '__main__':
    def stop(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')
    signal.signal(signal.SIGTERM, stop)
    main()
