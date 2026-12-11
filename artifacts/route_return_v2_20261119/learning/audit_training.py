"""Verify native action receipts, delayed outcome assignment and PPO provenance."""
from collections import Counter
import gzip
import json
from pathlib import Path

from mpyq import MPQArchive
import numpy as np
from s2protocol import versions

from route_train import ARMS, BATCH, BUDGET, SEEDS, load_json, save_json, sha, source
from route_runtime import BASE_POLICY, HERE, RoutePolicy
from phase_runtime import digest
from policy import Policy


def read_lines(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt') as stream:
        return [json.loads(line) for line in stream]


def audit(arm, seed):
    out = HERE / arm / f'seed-{seed}'
    summary = load_json(out / 'summary.json')
    protocol = load_json(HERE / 'protocol.json')
    assert summary['status'] == 'complete' and summary['protocol_sha256'] == sha(HERE / 'protocol.json')
    assert summary['weights'] == protocol['weights'][arm]
    events = read_lines(out / 'events.jsonl.gz')
    episodes = read_lines(out / 'episodes.jsonl')
    assert len(events) == sum(e['steps'] for e in episodes) == BUDGET
    assert [e['env_step'] for e in events] == list(range(1, BUDGET + 1))
    for ep in episodes:
        replay = Path(ep['replay'])
        assert ep['replay_sha256'] == sha(replay)
        archive = MPQArchive(str(replay))
        header = versions.latest().decode_replay_header(archive.header['user_data_header']['content'])
        assert header['m_version']['m_baseBuild'] == 75689
        assert header['m_elapsedGameLoops'] == 2 + ep['steps'] * 8 and archive.read_file('replay.game.events')
    counts = Counter()
    counts.update(replays=len(episodes), completed_games=sum(e['complete'] for e in episodes))
    first_batch = []
    parent = Policy.load(BASE_POLICY)
    first_seen = set()
    for i, update in enumerate(summary['updates']):
        head = RoutePolicy.load(out / 'checkpoints' / f'v{i}.json')
        rollout = out / 'batches' / f'b{i + 1}.jsonl'
        assert update['rollout_sha256'] == sha(rollout)
        assert update['parent_head_sha256'] == sha(out / 'checkpoints' / f'v{i}.json')
        assert update['head_sha256'] == sha(out / 'checkpoints' / f'v{i + 1}.json')
        tokens = {r['env_step']: r for r in read_lines(rollout)}
        group = events[i * BATCH:(i + 1) * BATCH]
        eligible = marked = 0
        for j, event in enumerate(group):
            actions = event['actions']
            assert all(event['masks'][k][a] for k, a in enumerate(actions))
            if i == 0:
                first_batch.append((event['before_sha256'], tuple(actions)))
            if event['owner'] is None:
                continue
            counts['option_steps'] += 1
            token = tokens[event['env_step']]
            if event['started']:
                parent.reset()
            assert digest(parent.hidden) == event['parent_hidden_before_sha256']
            mask = np.array(token['mask'], dtype=bool)
            base_action, _, _ = parent.act(np.array(token['obs'], dtype=np.float32), mask, None, True)
            assert digest(parent.hidden) == event['parent_hidden_after_sha256']
            if not event['route_eligible']:
                assert actions[event['owner']] == (6 + event['target'] if event['return_eligible'] else base_action)
            elif len(event['route_lower_moves']) == 1:
                assert actions[event['owner']] == event['route_lower_moves'][0]
            active = bool(event['owner_cd'] > 8 and not event['phase_prior_accepted_move'] and
                          len((event['route'] or {}).get('lower_moves', [])) >= 2)
            assert active == event['trainable_competition'] == token['trainable_competition']
            key = (event['episode'], event['invocation'])
            first = active and key not in first_seen
            assert token['first_competition'] == first
            if active:
                eligible += 1
                first_seen.add(key)
                counts['trainable_decisions'] += 1
                counts['different_from_strong'] += actions[event['owner']] != event['route_rule_choice']
                known = event['route_target_margin']
                route = event['route']
                values = []
                for direction in range(2, 6):
                    y = route['projected_exposure'].get(str(direction))
                    z = known.get(str(direction))
                    values += [direction in route['lower_moves'], y is not None, 0 if y is None else y / 5,
                               z is not None, 0 if z is None else np.clip(z / 4, -1, 1)]
                f = np.concatenate([parent.hidden, np.asarray(values, np.float32)])
                assert np.array_equal(f, np.asarray(token['route_features'], np.float32))
                raw = np.asarray(token['base_logits'], np.float32)
                lower = route['lower_moves']
                tied = [a for a in lower if route['projected_exposure'][str(a)] == min(route['projected_exposure'][str(u)] for u in lower)]
                keep = [a for a in tied if known[str(a)] is not None and known[str(a)] >= 0]
                if all(known[str(a)] is not None for a in tied) and keep:
                    tied = keep
                strong = min(tied, key=lambda a: (-raw[a], a))
                assert strong == event['route_rule_choice']
                logits = .25 * np.clip(raw - raw[mask].max(), -2., 0.)
                logits[lower] += 1.
                logits[strong] += 2.
                assert np.array_equal(logits, np.asarray(token['route_prior_logits'], np.float32))
                logits += head.weight @ f + head.bias
                logits = np.where(mask, logits, -1e9)
                probs = np.exp((logits - logits.max()).astype(np.float64))
                assert abs(np.log(probs[token['action']] / probs.sum()) - token['logp']) < 1e-5
            signal = 0.
            if first:
                segment = []
                for q in group[j:j + 4]:
                    if q['episode'] != key[0] or q['invocation'] != key[1]:
                        break
                    segment.append(q)
                    if q['option_end']:
                        break
                end = segment[-1]
                if end['option_end'] is None or end['option_end'] == 'time_limit':
                    counts['censored_first'] += 1
                else:
                    route = event['route']
                    safe = bool(route['move_accepted'] and route['displaced'] and route['same_roster_observed_lower'])
                    returned = any(q['bound_attack_reset'] and q['native_submissions'][q['owner']] == 'accepted' for q in segment[1:])
                    jvalue = int(safe and returned and end['owner_alive_after'])
                    cost = max(0., min(1., event['owner_hp_before'] - end['owner_hp_after'])) if end['owner_alive_after'] else 1.
                    assert token['joint_outcome']['J'] == jvalue and token['joint_outcome']['L'] == cost
                    signal = jvalue - protocol['loss_weight'] * cost
                    counts['labeled_first'] += 1
                    counts['joint_success'] += jvalue
                    counts['physical_first'] += safe
                    counts['owner_deaths'] += not end['owner_alive_after']
                    counts['positive_signal'] += signal > 0
                    counts['negative_signal'] += signal < 0
            assert token['joint_signal'] == signal
            marked += bool(signal)
        assert update['eligible_steps'] == eligible and update['marked_reward_rows'] == marked
        assert update['realized_nonzero_bonus_rows'] == (marked if summary['weights'] else 0)
        counts['weighted_nonzero'] += update['realized_nonzero_bonus_rows']
        counts['optimizer_steps'] += update['optimizer_steps']
    assert summary['phase_counts']['first_decisions'] == counts['censored_first'] + counts['labeled_first']
    assert counts['trainable_decisions'] == summary['phase_counts']['competitive']
    assert summary['final_head_sha256'] == sha(out / 'policy.json')
    return dict(counts=counts, final_sha256=summary['final_head_sha256'], summary_sha256=sha(out / 'summary.json')), first_batch


def audit_all():
    protocol = load_json(HERE / 'protocol.json')
    assert protocol['source_sha256'] == source()
    audits = {}
    paired_updates = {}
    for seed in SEEDS:
        pair = []
        for arm in ARMS:
            audit_arm, first_batch = audit(arm, seed)
            audits[f'{arm}_{seed}'] = audit_arm
            pair.append(first_batch)
        assert pair[0] == pair[1] and len(pair[0]) == BATCH
        heads, source_batches = [], []
        for arm in ARMS:
            directory = HERE / arm / f'seed-{seed}'
            source_batches.append(sha(directory / 'batches/b1.jsonl'))
            heads.append(RoutePolicy.load(directory / 'checkpoints/v1.json'))
        assert len(set(source_batches)) == 1
        dist = float(np.linalg.norm(np.r_[(heads[0].weight - heads[1].weight).flatten(), heads[0].bias - heads[1].bias]))
        if protocol['weights']['revised'] > 0:
            assert dist > 0
        paired_updates[str(seed)] = dict(common_batch_sha256=source_batches[0], parameters_l2_after_first_update=dist)
    save_json(HERE / 'training_audit.json', dict(status='complete', total_native_steps=6 * BUDGET,
              first_paired_updates=paired_updates, common_initial_trajectory_steps_per_seed=BATCH, seed_validation='Three heads share frozen v8/172.', arms=audits))
    print(json.dumps(audits))


if __name__ == '__main__':
    audit_all()
