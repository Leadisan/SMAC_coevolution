"""Isolated, one-opportunity Skill selection experiment; upstream files unchanged."""
from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / 'SMAC_skills/sc2_skill_adapter'
sys.path.insert(0, str(ADAPTER))
from bridge import runner, skill_runtime
from bridge.config import digest, load_config
from bridge.scenarios import generate_manifest, validate_manifest

BASE_MANAGER = skill_runtime.load_manager('current')
FLAGS = ['--method', 'adaptive-skill', '--skill-version', 'current',
         '--adaptive-window-fire', '--adaptive-range-preserving-move',
         '--adaptive-target-scoring', '--pair-mode', 'off', '--native-teacher-control', 'off']
FEATURES = ('alive_fraction', 'visible_per_alive', 'mean_ally_hp', 'min_ally_hp',
            'mean_enemy_hp', 'min_enemy_hp', 'visible_hp_ratio', 'low_ally_fraction',
            'ready_fraction', 'available_attack_fraction', 'recent_ally_loss',
            'retreat_fraction', 'base_attack_fraction', 'candidate_attack_fraction',
            'changed_fraction', 'ranged_fraction', 'team_spread', 'elapsed_steps')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen_sources():
    paths = list((ROOT / 'skill_evolution').glob('*.py'))
    paths += list((ADAPTER / 'bridge').glob('*.py'))
    paths += skill_runtime.source_files('current')
    paths += [ROOT / 'smacv2/smacv2/env/starcraft2' / f for f in
              ('starcraft2.py', 'wrapper.py', 'distributions.py')]
    paths += [ROOT / 'smacv2/smacv2/env/starcraft2/maps/SMAC_Maps/10gen_protoss.SC2Map',
              ROOT / 'StarCraftII/Versions/Base75689/SC2_x64']
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths))}


def features(payload, baseline, candidate, telemetry, n_agents):
    state = payload['state']
    allies = [u for u in state['allies'].values() if u['alive']]
    enemies = list(state['visible_enemies'].values())
    assert allies and enemies
    ratio = lambda u: (u['health'] + u['shield']) / max(1, u['max_health'] + u['max_shield'])
    ah, eh = list(map(ratio, allies)), list(map(ratio, enemies))
    n = len(allies)
    ax = statistics.mean(u['position'][0] for u in allies)
    ay = statistics.mean(u['position'][1] for u in allies)
    values = (n / n_agents, len(enemies) / n, statistics.mean(ah), min(ah),
              statistics.mean(eh), min(eh),
              min(10, sum(u['effective_health'] for u in allies) /
                  max(1, sum(u['effective_health'] for u in enemies))),
              sum(v < .3 for v in ah) / n,
              sum(u['weapon_ready'] for u in allies) / n,
              sum(any(int(a) >= 6 for a in q['criteria']) for q in payload['questions'].values()) / n,
              sum(u['health_lost_since_previous_decision'] + u['shield_lost_since_previous_decision']
                  for u in allies) / max(1, sum(u['max_health'] + u['max_shield'] for u in allies)),
              len(telemetry.get('retreat_units', [])) / n,
              sum(a >= 6 for a in baseline) / n, sum(a >= 6 for a in candidate) / n,
              sum(a != b for a, b in zip(baseline, candidate)) / n,
              sum(u['unit_type_id'] != 73 for u in allies) / n,
              statistics.mean(math.hypot(u['position'][0]-ax, u['position'][1]-ay) for u in allies) / 32,
              state['game_loop'] / state['step_mul'])
    result = dict(zip(FEATURES, values))
    assert all(math.isfinite(v) for v in result.values())
    return result


def predict(node, x):
    while 'feature' in node:
        node = node['left'] if x[node['feature']] <= node['threshold'] else node['right']
    return node['gain_win']


class RouterManager:
    """Preview independent copies; commit exactly one manager, once per episode."""
    def __init__(self, *, mode, model=None, **kwargs):
        self.manager = BASE_MANAGER(**kwargs)
        self.mode, self.model = mode, model
        self.used = False

    def __getattr__(self, name):
        return getattr(self.manager, name)

    def reset(self):
        self.manager.reset()
        self.used = False

    def step(self, payload, n_agents):
        before = self.manager
        baseline = copy.deepcopy(before)
        actions, telemetry = baseline.step(payload, n_agents)
        opportunity = None
        selected = 'BASE'
        if not self.used and telemetry.get('retreat_units') and payload['state']['visible_enemies']:
            alternative = copy.deepcopy(before)
            alternative.select('focus_fire_budget', posture='balanced')
            proposed, alt_telemetry = alternative.step(payload, n_agents)
            legal = isinstance(proposed, list) and len(proposed) == n_agents
            if legal:
                for i, a in enumerate(proposed):
                    q = payload['questions'].get(f'u{i}')
                    legal = legal and (str(a) in q['criteria'] if q else a == 0)
            if legal and proposed != actions:
                x = features(payload, actions, proposed, telemetry, n_agents)
                gain = predict(self.model['tree'], x) if self.mode == 'model' else None
                choose = self.mode == 'candidate' or (self.mode == 'model' and gain > 0)
                # Exclude cumulative stats from the policy-memory fingerprint.
                memory = {k: v for k, v in vars(before).items() if k != 'stats'}
                opportunity = {'features': x, 'base_actions': actions, 'candidate_actions': proposed,
                               'base_skill': before.current_skill, 'candidate_skill': 'focus_fire_budget',
                               'base_retreat_units': telemetry['retreat_units'],
                               'memory_sha256': digest(memory), 'predicted_gain_win': gain,
                               'selected': 'CANDIDATE' if choose else 'BASE'}
                self.used = True
                if choose:
                    baseline, actions, telemetry = alternative, proposed, alt_telemetry
                    selected = 'CANDIDATE'
        self.manager = baseline
        telemetry['skill_router'] = {'version': 1, 'mode': self.mode, 'opportunity': opportunity,
                                     'selected_now': selected, 'opportunity_consumed': self.used}
        return actions, telemetry


def prepare(output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    cfg = load_config(5, 'protoss')
    cfg['unit_balance'] = 'native'
    manifests = {name: generate_manifest(cfg, count, seed) for name, count, seed in
                 [('smoke', 2, 83000), ('development', 32, 84000), ('holdout', 32, 94000)]}
    groups = [r['sha256'] for m in manifests.values() for r in m['episodes']]
    assert len(groups) == len(set(groups))
    protocol = {'version': 1, 'name': 'one_window_focus_switch_v1',
                'objective': 'held-out paired battle win rate', 'flags': FLAGS,
                'opportunity': 'first legal action disagreement when baseline proposes retreat',
                'candidate': 'switch entire team to existing focus_fire_budget for at most four steps',
                'continuation': 'same adaptive controller, reading actual new observations',
                'opportunities_per_episode': 1, 'features': FEATURES,
                'fit': {'target': 'candidate_win_minus_base_win', 'max_depth': 2,
                        'min_leaf_groups': 4, 'min_training_groups': 12, 'select': 'predicted_gain_win > 0'},
                'splits': {k: {'count': len(v['episodes']), 'sha256': v['sha256']} for k, v in manifests.items()},
                'evidence_kind': 'matched_observed_prefix',
                'source_hashes': frozen_sources(), 'teacher': 'off',
                'promotion': 'pilot only; no default policy replacement; no stable gain claim from small sample',
                'noise_gate': 'two smoke games plain vs shadow must have identical observations/actions/results',
                'holdout': 'sealed until all development fitting is complete; no retuning on its outcomes'}
    write(output / 'protocol.json', protocol)
    for name, manifest in manifests.items():
        write(output / f'{name}.json', manifest)
    for rel in protocol['source_hashes']:
        if rel.endswith('.py'):
            p = output / 'source_snapshot' / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes((ROOT / rel).read_bytes())
    print(json.dumps({'prepared': str(output), 'scenarios': len(groups)}))


def run(study, split, mode, output, model_path=None):
    study, output = Path(study).resolve(), Path(output).resolve()
    protocol = read(study / 'protocol.json')
    if frozen_sources() != protocol['source_hashes']:
        raise ValueError('Frozen sources changed. Prepare a new study instead of mixing protocols.')
    manifest = read(study / f'{split}.json')
    validate_manifest(manifest)
    assert manifest['sha256'] == protocol['splits'][split]['sha256']
    model = read(model_path) if model_path else None
    if (mode == 'model') != (model is not None):
        raise ValueError('Only model mode requires --model')
    if model:
        assert model['protocol_sha256'] == sha(study / 'protocol.json')
        assert not set(model['training_groups']) & {e['sha256'] for e in manifest['episodes']}
    if split == 'holdout':
        if not (study / 'model/model.json').exists():
            raise ValueError('Freeze the development model before accessing holdout')
        if mode not in ('base', 'model'):
            raise ValueError('Holdout is only for base/model evaluation')
    if mode != 'plain':
        skill_runtime.load_manager = lambda version='current': lambda **kwargs: RouterManager(mode=mode, model=model, **kwargs)
    old_write = runner.write_json
    def write_with_provenance(path, data):
        if Path(path).name == 'run.json':
            data = {**data, 'router_experiment': {'mode': mode, 'split': split,
                    'protocol_sha256': sha(study / 'protocol.json'),
                    'source_hashes': protocol['source_hashes'],
                    'model_sha256': sha(model_path) if model_path else None}}
        old_write(path, data)
    runner.write_json = write_with_provenance
    args = runner.parser().parse_args(['run', *FLAGS, '--manifest', str(study / f'{split}.json'),
                                     '--output-dir', str(output), '--sc2-path', str(ROOT / 'StarCraftII')])
    result = asyncio.run(runner.evaluate(args, manifest, 'adaptive-skill', output))
    if result['status'] != 'complete':
        raise RuntimeError(result['error'])


def load_run(path):
    path = Path(path)
    out = {key: read(path / (key + '.json')) for key in ('run', 'summary', 'manifest', 'episodes')}
    s = out['summary']
    assert s['status'] == 'complete' and s['error'] is None
    assert s['completed_episodes'] == s['expected_episodes'] == len(out['episodes'])
    assert len(list((path / 'replays').glob('*.SC2Replay'))) == len(out['episodes'])
    out['events'] = [json.loads(line) for line in (path / 'events.jsonl').open()]
    out['path'] = str(path.resolve())
    return out


def episode_trace(run, episode):
    events = [e for e in run['events'] if e.get('episode') == episode]
    observations = {e['step']: e['payload'] for e in events if e['event'] == 'skill_observation'}
    steps = {e['step']-1: e for e in events if e['event'] == 'step'}
    decisions = {e['step']: e for e in events if e['event'] == 'skill_step'}
    opportunities = [(s, e['skill_router']['opportunity']) for s, e in decisions.items()
                     if e.get('skill_router', {}).get('opportunity')]
    starts = [e for e in events if e['event'] == 'episode_started']
    assert len(starts) == 1 and len(opportunities) <= 1
    assert observations.keys() == steps.keys() == decisions.keys()
    assert len(steps) == run['episodes'][episode-1]['steps']
    assert steps[max(steps)]['terminated']
    for s, e in steps.items():
        f = e['feedback']
        assert f['response_mapping'] == 'exact' and f['to_game_loop'] - f['from_game_loop'] == 8
        for i, a in enumerate(e['actions']):
            q = observations[s]['questions'].get(f'u{i}')
            assert str(a) in q['criteria'] if q else a == 0
        expected = decisions[s].get('skill_router', {}).get('opportunity')
        if expected:
            key = 'candidate_actions' if expected['selected'] == 'CANDIDATE' else 'base_actions'
            assert e['actions'] == expected[key]
    return observations, steps, opportunities, starts[0]


def compare(base_path, other_path, *, identity=False):
    base, other = load_run(base_path), load_run(other_path)
    for key in ('manifest_sha256', 'source_hashes', 'versions', 'env_args', 'skill_parameters'):
        assert base['run'][key] == other['run'][key], key
    assert base['run']['router_experiment']['protocol_sha256'] == other['run']['router_experiment']['protocol_sha256']
    rows, rejected, pairs = [], [], []
    for b, c in zip(base['episodes'], other['episodes']):
        assert b['episode'] == c['episode']
        assert b['scenario_sha256'] == c['scenario_sha256']
        assert b['initial_state_sha256'] == c['initial_state_sha256']
        ep = b['episode']
        bo, bs, bx, start_b = episode_trace(base, ep)
        co, cs, cx, start_c = episode_trace(other, ep)
        assert start_b == start_c
        dw = int(c['outcome'] == 'win') - int(b['outcome'] == 'win')
        dr = c['reward'] - b['reward']
        pairs.append({'episode': ep, 'group_id': b['scenario_sha256'], 'base': b['outcome'],
                      'other': c['outcome'], 'delta_win': dw, 'delta_reward': dr,
                      'base_steps': b['steps'], 'other_steps': c['steps'],
                      'opportunity': bool(bx),
                      'selected_candidate': bool(cx and cx[0][1]['selected'] == 'CANDIDATE')})
        if identity or not bx:
            assert bo == co and bs == cs, ('identity failure', ep)
            assert dw == dr == 0
            if not bx and not identity:
                assert not cx
            if identity:
                continue
        try:
            assert len(bx) == len(cx) == 1, 'no_opportunity'
            t, b_event = bx[0]
            u, c_event = cx[0]
            assert t == u, 'opportunity_time'
            for k in ('features', 'base_actions', 'candidate_actions', 'memory_sha256'):
                assert b_event[k] == c_event[k], k
            assert {s: v for s, v in bo.items() if s <= t} == {s: v for s, v in co.items() if s <= t}, 'observed_prefix'
            assert {s: v for s, v in bs.items() if s < t} == {s: v for s, v in cs.items() if s < t}, 'action_feedback_prefix'
            assert b_event['selected'] == 'BASE'
            if c_event['selected'] == 'BASE':
                assert bo == co and bs == cs and dw == dr == 0, 'model_base_identity'
                continue
            # Training evidence is an entire Skill switch; several units may differ.
            # Verify changed commands were accepted, but retain failures in overall pairs.
            for i, (a, z) in enumerate(zip(bs[t]['actions'], cs[t]['actions'])):
                if a != z:
                    for e in (bs[t], cs[t]):
                        feedback = e['feedback']['actors'][f'u{i}']
                        assert feedback['submission'] == 'accepted', 'intervention_command_rejected'
            rows.append({'group_id': b['scenario_sha256'], 'episode': ep,
                         'sc2_seed': base['manifest']['episodes'][ep-1]['sc2_seed'],
                         'step': t, 'features': b_event['features'], 'delta_win': dw,
                         'delta_reward': dr, 'base_outcome': b['outcome'], 'candidate_outcome': c['outcome'],
                         'evidence_kind': 'matched_observed_prefix'})
        except AssertionError as e:
            rejected.append({'episode': ep, 'reason': str(e)})
    n = len(pairs)
    import random
    rng = random.Random(24811)
    boot = sorted(sum(rng.choice(pairs)['delta_win'] for _ in pairs)/n for _ in range(10000))
    good, bad = sum(r['delta_win'] > 0 for r in pairs), sum(r['delta_win'] < 0 for r in pairs)
    discordant = good + bad
    pval = min(1., 2*sum(math.comb(discordant, i) for i in range(min(good,bad)+1))/2**discordant) if discordant else 1.
    return {'status': 'complete', 'base': base['path'], 'other': other['path'],
            'identity': identity, 'n_pairs': n, 'rows': rows, 'rejected': rejected, 'pairs': pairs,
            'summary': {'base_wins': sum(r['base']=='win' for r in pairs),
                        'other_wins': sum(r['other']=='win' for r in pairs),
                        'net_wins': good-bad, 'gained_wins': good, 'lost_wins': bad,
                        'paired_win_difference': (good-bad)/n,
                        'paired_bootstrap_95': [boot[249], boot[9749]], 'exact_mcnemar_p': pval,
                        'mean_reward_difference': statistics.mean(r['delta_reward'] for r in pairs),
                        'opportunity_games': sum(r['opportunity'] for r in pairs),
                        'selected_games': sum(r['selected_candidate'] for r in pairs)},
            'protocol_sha256': base['run']['router_experiment']['protocol_sha256']}


def fit_tree(rows, depth=0):
    value = statistics.mean(r['delta_win'] for r in rows)
    node = {'gain_win': value, 'gain_reward': statistics.mean(r['delta_reward'] for r in rows),
            'n_groups': len(rows), 'groups': [r['group_id'] for r in rows]}
    if depth >= 2 or len(rows) < 8:
        return node
    loss = lambda rs: sum((r['delta_win'] - statistics.mean(v['delta_win'] for v in rs))**2 for r in rs)
    best, best_loss = None, loss(rows)
    for name in FEATURES:
        vals = sorted({r['features'][name] for r in rows})
        for low, high in zip(vals, vals[1:]):
            threshold = (low+high)/2
            left = [r for r in rows if r['features'][name] <= threshold]
            right = [r for r in rows if r['features'][name] > threshold]
            if min(len(left), len(right)) < 4:
                continue
            error = loss(left) + loss(right)
            if error < best_loss - 1e-12:
                best_loss, best = error, (name, threshold, left, right)
    if best:
        name, threshold, left, right = best
        node.update(feature=name, threshold=threshold, left=fit_tree(left, depth+1), right=fit_tree(right, depth+1))
    return node


def export_tree(node, indent=4):
    pad = ' '*indent
    if 'feature' not in node:
        return pad + 'return ' + repr(node['gain_win']) + '\n'
    return (pad + f'if x[{node["feature"]!r}] <= {node["threshold"]!r}:\n' + export_tree(node['left'], indent+4)
            + pad + 'else:\n' + export_tree(node['right'], indent+4))


def fit(study, comparison):
    study = Path(study)
    data = read(comparison)
    assert data['protocol_sha256'] == sha(study / 'protocol.json')
    assert read(Path(data['base'])/'run.json')['router_experiment']['split'] == 'development'
    assert read(Path(data['other'])/'run.json')['router_experiment']['mode'] == 'candidate'
    rows = data['rows']
    assert len(rows) >= 12, 'Too few independent intervention examples; do not lower the gate'
    groups = [r['group_id'] for r in rows]
    assert len(groups) == len(set(groups))
    tree = fit_tree(rows)
    model = {'version': 1, 'protocol_sha256': data['protocol_sha256'], 'features': FEATURES,
             'target': 'candidate_win_minus_base_win', 'training_groups': groups,
             'dataset_sha256': sha(comparison), 'tree': tree, 'status': 'fitted_not_game_validated'}
    write(study/'model/model.json', model)
    source = '# Generated from model.json; positive gain selects the candidate.\n' + 'def score(x):\n' + export_tree(tree)
    (study/'model/router_export.py').write_text(source)
    namespace = {}
    exec(compile(source, 'router_export.py', 'exec'), namespace)
    for row in rows:
        assert namespace['score'](row['features']) == predict(tree, row['features'])
    selected = [r for r in rows if predict(tree, r['features']) > 0]
    write(study/'model/fit_report.json', {'training_groups': len(rows), 'selected_training_groups': len(selected),
          'in_sample_net_wins': sum(r['delta_win'] for r in selected), 'export_identity': True,
          'claim': 'training-set reuse only; held-out complete episodes required'})
    print(json.dumps({'model': str(study/'model/model.json'), 'training_groups': len(rows)}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('prepare'); q.add_argument('--output', required=True, type=Path)
    q = sub.add_parser('run')
    q.add_argument('--study', required=True, type=Path)
    q.add_argument('--split', required=True, choices=('smoke','development','holdout'))
    q.add_argument('--mode', required=True, choices=('plain','base','candidate','model'))
    q.add_argument('--output', required=True, type=Path); q.add_argument('--model', type=Path)
    q = sub.add_parser('compare')
    q.add_argument('--base', required=True, type=Path); q.add_argument('--other', required=True, type=Path)
    q.add_argument('--output', required=True, type=Path); q.add_argument('--identity', action='store_true')
    q = sub.add_parser('fit'); q.add_argument('--study', required=True, type=Path)
    q.add_argument('--comparison', required=True, type=Path)
    a = p.parse_args()
    if a.command == 'prepare': prepare(a.output)
    elif a.command == 'run': run(a.study, a.split, a.mode, a.output, a.model)
    elif a.command == 'compare':
        result = compare(a.base, a.other, identity=a.identity)
        write(a.output, result)
        print(json.dumps(result['summary']))
    elif a.command == 'fit': fit(a.study, a.comparison)


if __name__ == '__main__':
    main()
