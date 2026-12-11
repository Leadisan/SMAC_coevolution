"""Work order #L-8, phase B: evaluation tables and pure-behaviour diagnostics of the Round 1 Zerg groups (rl_v4).

  l8_r1_diagnostics.py [--base-dir rl_v4/runs/r1_explore] [--out FILE.md] [--per-split 300]

Reads only what l8_r1.py wrote, for every group whose evaluations on z_dev and z_dev2 are complete (a latent group:
every fixed z).  Per group:
  1. the same-opening table with the four opening cells (incumbent 371/600, BEST_Z_EXPERT 401/600, the BC base
     164/300 on z_dev), then per arm the mean and the sample standard deviation over its completed seeds;
  2. the sampling win rate of every training generation (curve.jsonl);
  3. for a latent group, per z: wins; pure behaviour descriptors (rl_v4.diagnostics.behavior_descriptor reads neither
     outcome nor damage); the pairwise action disagreement on a COMMON reference history (each latent advances its own
     memory over the recorded beats of the z=0 evaluation episodes and proposes greedily; never compared on different
     rolled-out states); a verdict on mode collapse; the per-game complementarity table; the Oracle union; and the
     group-held-out 5-fold public-observation router (rl_v4.diagnostics.cross_validated_router) on the features the
     collector stored at the decision entry.
"""
import argparse
import importlib.util
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

TZ = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129')
S = TZ.parent / 'protoss95_glm_20261125'
for path in (S, TZ / 'scripts'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
from rl_v4.diagnostics import behavior_descriptor, build_routing_dataset, cross_validated_router, pairwise_action_disagreement   # noqa: E402
from rl_v4.numpy_inference import NumpyLatentPolicy   # noqa: E402

spec = importlib.util.spec_from_file_location('l8_z600_table', TZ / 'scripts/l8_z600_table.py')
table = importlib.util.module_from_spec(spec)
spec.loader.exec_module(table)

SPLITS = ('z_dev', 'z_dev2')
EPISODE_KEYS = ('alive', 'enemy_mask', 'actions', 'legal', 'valid', 'combat_started', 'enemy_edges', 'ally_edges')
FRAME_KEYS = ('allies', 'enemies', 'summary', 'global', 'legal', 'alive', 'enemy_mask', 'reset', 'valid', 'roles', 'self_geometry', 'ally_edges', 'enemy_edges')
HISTORY_KEYS = ('prev_exec_action', 'prev_base_action')
COLLAPSE_DISAGREEMENT, COLLAPSE_COMPLEMENT, COMPLEMENT_GAIN = 0.05, 0.03, 15     # shares of decisions / of games / games over the best single z


def episodes(root):
    """(position, episode folder, record) of one evaluation root written through slice and retry directories."""
    return [(int(path.parent.name[:5]), path.parent, json.loads(path.read_text()))
            for path in sorted(Path(root).glob('*/[0-9][0-9][0-9][0-9][0-9]_*/result.json'))]


def eval_root(group, split, z=None):
    return group / ('eval_%s' % split) / ('' if z is None else 'z%d' % z)


def complete(root):
    summary = json.loads((root / 'summary.json').read_text()) if (root / 'summary.json').is_file() else {}
    return summary.get('kind') == 'eval' and not summary.get('problems') and summary.get('games', 0) > 0


def group_spec(group):
    return json.loads((group / 'group.json').read_text())


def pairing(games, reference, keys):
    """rescued / lost / net / exact p of a {key: won} arm against the base records over the same keys."""
    rescued = sum(games[k] and not reference[k]['outcome'] for k in keys)
    lost = sum(reference[k]['outcome'] and not games[k] for k in keys)
    return '%d / %d / %+d / %.4f' % (rescued, lost, rescued - lost, table.mcnemar(rescued, lost))


def latents_of(spec_):
    return range(spec_['latents']) if spec_['latents'] else (None,)


def wins_of(group):
    """(wins, games, per-latent wins) of a group with complete evaluations."""
    spec_ = group_spec(group)
    per_z = {z: [rec for split in SPLITS for _, _, rec in episodes(eval_root(group, split, z))] for z in latents_of(spec_)}
    return sum(rec['outcome'] == 'win' for recs in per_z.values() for rec in recs), sum(len(recs) for recs in per_z.values()), \
        {z: sum(rec['outcome'] == 'win' for rec in recs) for z, recs in per_z.items()}


def behavior(group, spec_):
    """Per z the mean pure-behaviour descriptors over its evaluation episodes, and the pairwise action disagreement
    of the latents' greedy proposals on the common reference history of the z=0 evaluation episodes."""
    policy = NumpyLatentPolicy.load(group / ('g%02d' % spec_['generations']) / 'model.npz')
    count = policy.num_latents
    descriptors = {z: [] for z in range(count)}
    for z in range(count):
        for split in SPLITS:
            for _, folder, _ in episodes(eval_root(group, split, z)):
                with np.load(folder / 'episode.npz', allow_pickle=False) as data:
                    descriptors[z].append(behavior_descriptor({key: data[key] for key in EPISODE_KEYS}))
    matrix, support = np.zeros((count, count)), 0
    for split in SPLITS:
        for _, folder, _ in episodes(eval_root(group, split, 0)):
            with np.load(folder / 'episode.npz', allow_pickle=False) as data:
                steps, alive, legal = len(data['valid']), data['alive'], data['legal']
                proposals = np.empty((count, steps, 5), np.int64)
                for z in range(count):
                    hidden = critic = None
                    for t in range(steps):
                        batch = {key: data[key][t][None] for key in FRAME_KEYS}
                        batch.update({key: data[key][t][None] for key in HISTORY_KEYS if key in data})
                        batch['latent_z'] = np.array([z])              # as the collector feeds it: one integer per episode
                        out = policy.step(batch, hidden, critic)
                        hidden, critic = out['final_hidden'], out['final_critic_hidden']
                        proposals[z, t] = out['logits'][0].argmax(-1)
            report = pairwise_action_disagreement(proposals, alive, legal)
            matrix += np.asarray(report['pairwise_action_disagreement'], float) * report['reference_live_unit_steps']
            support += report['reference_live_unit_steps']
    return descriptors, (matrix / support if support else matrix).tolist(), int(support)


def latent_section(group, lines, per_split):
    name, spec_ = group.name, group_spec(group)
    count = spec_['latents']
    per_z = {z: [rec for split in SPLITS for _, _, rec in episodes(eval_root(group, split, z))] for z in range(count)}
    outcomes = {z: {(split, position): rec['outcome'] == 'win' for split in SPLITS for position, _, rec in episodes(eval_root(group, split, z))} for z in range(count)}
    base, bc = table.load('runs:incumbent'), table.load('only:z_dev:zerg_rl/runs/bc_s3_h128/eval_zdev_full_team')
    total = 2 * per_split
    lines += ['### %s: the %d fixed latents on z_dev %d + z_dev2 %d' % (name, count, per_split, per_split), '',
              '| z | %d 局胜率 | z_dev | z_dev2 | 对现役 371：救/丢/净/p | 对 BC 基座（z_dev 164）：救/丢/净/p |' % total,
              '|---|---:|---:|---:|---:|---:|']
    for z in range(count):
        games = outcomes[z]
        lines.append('| z=%d | %d/%d（%.1f%%） | %d/%d | %d/%d | %s | %s |' % (
            z, sum(games.values()), total, 100 * sum(games.values()) / total,
            sum(games[k] for k in games if k[0] == 'z_dev'), per_split, sum(games[k] for k in games if k[0] == 'z_dev2'), per_split,
            pairing(games, base, list(games)), pairing(games, bc, [k for k in games if k in bc])))
    union = sum(any(outcomes[z][k] for z in range(count)) for k in outcomes[0])
    best = max(range(count), key=lambda z: sum(outcomes[z].values()))
    best_wins = sum(outcomes[best].values())
    lines += ['', 'Oracle union over the %d latents: %d/%d; the best single latent is z=%d with %d/%d.' % (count, union, total, best, best_wins, total), '',
              'Per-game complementarity, rescued / lost / net / exact p of the row latent against the column latent:', '',
              '| | %s |' % ' | '.join('z=%d' % z for z in range(count)), '|---|' + '---:|' * count]
    for a in range(count):
        cells = []
        for b in range(count):
            rescued = sum(outcomes[a][k] and not outcomes[b][k] for k in outcomes[a])
            lost = sum(outcomes[b][k] and not outcomes[a][k] for k in outcomes[a])
            cells.append('%d / %d / %+d / %.3f' % (rescued, lost, rescued - lost, table.mcnemar(rescued, lost)))
        lines.append('| z=%d | %s |' % (a, ' | '.join(cells)))
    try:
        descriptors, disagreement, support = behavior(group, spec_)
    except Exception as exc:                                   # noqa: BLE001 - reported; the outcome tables above stand
        lines += ['', 'Behaviour descriptors and action disagreement could not be computed: %r' % (exc,)]
        descriptors = None
    if descriptors:
        lines += ['', 'Pure behaviour descriptors (means over the evaluation episodes of each latent; outcome, damage and terminal state are never read):', '',
                  '| z | contact_spread（接触拍我方两两距离均值） | combat_move_rate（交战期移动指令比例） | attack_concentration（集火比例） | 有接触拍的局数 |',
                  '|---|---:|---:|---:|---:|']
        means = {}
        for z in range(count):
            means[z] = {key: mean_of(descriptors[z], key) for key in ('contact_spread', 'combat_move_rate', 'attack_concentration')}
            lines.append('| z=%d | %.2f | %.3f | %.3f | %d / %d |' % (
                z, means[z]['contact_spread'], means[z]['combat_move_rate'], means[z]['attack_concentration'],
                sum(d['contact_spread'] is not None for d in descriptors[z]), total))
        off = [disagreement[a][b] for a in range(count) for b in range(a + 1, count)]
        lines += ['', 'Pairwise action disagreement on a common reference history (share of live unit-decisions at which the two latents\' greedy proposals differ; '
                  'each latent advances its own memory over the recorded beats of the z=0 evaluation episodes, %d live unit-decisions):' % support, '',
                  '| | %s |' % ' | '.join('z=%d' % z for z in range(count)), '|---|' + '---:|' * count]
        for a in range(count):
            lines.append('| z=%d | %s |' % (a, ' | '.join('%.1f%%' % (100 * disagreement[a][b]) for b in range(count))))
        same_games = max((sum(outcomes[a][k] != outcomes[b][k] for k in outcomes[a]) / total for a in range(count) for b in range(a + 1, count)), default=0.)
        if np.mean(off) < COLLAPSE_DISAGREEMENT and same_games < COLLAPSE_COMPLEMENT:
            verdict = '模式坍缩：各 z 的贪心提议几乎相同（平均分歧 %.1f%%，阈值 %.0f%%），胜负也基本重合（最大逐局差异 %.1f%%，阈值 %.0f%%）' % (
                100 * np.mean(off), 100 * COLLAPSE_DISAGREEMENT, 100 * same_games, 100 * COLLAPSE_COMPLEMENT)
        elif np.mean(off) < COLLAPSE_DISAGREEMENT:
            verdict = '提议趋同但胜负有别（平均分歧 %.1f%%，最大逐局胜负差异 %.1f%%）：差别来自被放大的微小分歧，不是稳定的模式分化' % (100 * np.mean(off), 100 * same_games)
        elif union - best_wins >= COMPLEMENT_GAIN:
            verdict = '未坍缩且互补：各 z 行为有别（平均分歧 %.1f%%），Oracle 并集比最佳单 z 多 %d 局' % (100 * np.mean(off), union - best_wins)
        else:
            verdict = '未坍缩但不互补：各 z 行为有别（平均分歧 %.1f%%），Oracle 并集只比最佳单 z 多 %d 局' % (100 * np.mean(off), union - best_wins)
        lines += ['', '**判定：%s。**' % verdict]
    try:
        data = build_routing_dataset({'z%d' % z: per_z[z] for z in range(count)})
        report = cross_validated_router(data['features'], data['wins'], data['groups'], folds=5, seed=17, candidate_names=data['candidate_names'])
        chosen = report['selected_candidate']
        lines += ['', 'Public-observation router over the latents: 5-fold, grouped by opening, held-out; features are the public state the collector stored at the decision entry.', '',
                  '| 留出路由胜率 | 对训练折最佳单 z：救/丢/净/p | 事后最佳单 z | 它的胜局 | 对它：救/丢/净/p | Oracle 并集 | 每个游戏被分给 |',
                  '|---|---:|---:|---:|---:|---:|---|',
                  '| %d/%d（%.1f%%） | %d / %d / %+d / %.4f | %s | %d/%d | %d / %d / %+d / %.4f | %d/%d | %s |' % (
                      round(report['heldout_router_win_rate'] * len(chosen)), len(chosen), 100 * report['heldout_router_win_rate'],
                      report['vs_train_fold_best_single']['rescued'], report['vs_train_fold_best_single']['lost'], report['vs_train_fold_best_single']['net'],
                      report['vs_train_fold_best_single']['mcnemar_p'], report['vs_posthoc_best_single']['candidate'],
                      report['candidate_wins'][data['candidate_names'].index(report['vs_posthoc_best_single']['candidate'])], len(chosen),
                      report['vs_posthoc_best_single']['rescued'], report['vs_posthoc_best_single']['lost'], report['vs_posthoc_best_single']['net'],
                      report['vs_posthoc_best_single']['mcnemar_p'], report['oracle_union_wins'], len(chosen),
                      ', '.join('%s: %d' % (n, chosen.count(i)) for i, n in enumerate(data['candidate_names'])))]
    except Exception as exc:                                   # noqa: BLE001
        lines += ['', 'Router could not be computed: %r' % (exc,)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base-dir', default=str(S / 'rl_v4/runs/r1_explore'))
    parser.add_argument('--out', default=str(TZ / 'logs/l8_r1_diagnostics.md'))
    parser.add_argument('--per-split', type=int, default=300, help='games per split (a smaller value only for a check of this script)')
    a = parser.parse_args()
    root = Path(a.base_dir)
    groups = sorted(p for p in root.glob('r1_*') if (p / 'group.json').is_file())
    done = [p for p in groups if all(complete(eval_root(p, split, z)) for split in SPLITS for z in latents_of(group_spec(p)))]
    lines = ['# Round 1 Zerg exploration (rl_v4): evaluation and pure-behaviour diagnostics', '',
             'Groups with complete evaluations on z_dev and z_dev2: %s.' % (', '.join(p.name for p in done) or 'none'), '']
    if done:
        arms = ['--base', 'runs:incumbent', 'BEST_Z_EXPERT=runs:z_v1_clean_fm48', 'BC base (z_dev only)=only:z_dev:zerg_rl/runs/bc_s3_h128/eval_zdev_full_team']
        for group in done:
            for z in latents_of(group_spec(group)):
                arms.append('%s%s=root:%s' % (group.name, '' if z is None else '/z%d' % z, eval_root(group, '{split}', z)))
        buffer = io.StringIO()
        saved, sys.argv = sys.argv, ['l8_z600_table.py'] + arms
        try:
            with redirect_stdout(buffer):
                table.main()
        finally:
            sys.argv = saved
        lines += [buffer.getvalue().rstrip(), '', '## Per arm over its completed seeds (%d-game win rate)' % (2 * a.per_split), '',
                  '| 臂 | 完成的种子 | 各种子胜局（潜变量臂按 z） | 600 局胜局：均值 ± 样本标准差 |', '|---|---|---|---:|']
        for arm in ('r1_base', 'r1_rnd', 'r1_latent4'):
            paths = [p for p in done if p.name.rsplit('_s', 1)[0] == arm]
            if not paths:
                lines.append('| %s | 无 | — | — |' % arm)
                continue
            per_seed = []
            for p in paths:
                wins, games, per_z = wins_of(p)
                if len(per_z) == 1:
                    per_seed.append(('种子 %s：%d 局' % (p.name.rsplit('_s', 1)[1], wins), float(wins)))
                else:                                     # a latent group has no single score: the mean of its latents
                    per_seed.append(('种子 %s：%s' % (p.name.rsplit('_s', 1)[1], ' / '.join('z%d %d' % (z, w) for z, w in per_z.items())),
                                     float(np.mean(list(per_z.values())))))
            mean, sd = mean_sd([v for _, v in per_seed])
            latent = bool(group_spec(paths[0])['latents'])
            kind = '各 z 平均胜局' if latent else '胜局'
            if len(paths) > 1:
                summary = '%s：%.1f ± %.1f 局（%.1f%% ± %.1f 个百分点）' % (kind, mean, sd, 100 * mean / (2 * a.per_split), 100 * sd / (2 * a.per_split))
            else:
                summary = '%s：%.1f 局（%.1f%%）；只有 1 个种子，无法估计方差' % (kind, mean, 100 * mean / (2 * a.per_split))
            lines.append('| %s | %s | %s | %s |' % (arm, ', '.join(p.name.rsplit('_s', 1)[1] for p in paths), '；'.join(s for s, _ in per_seed), summary))
        lines += ['', '## Sampling win rate by generation (stochastic training rollouts, 400 trajectories per generation)', '',
                  '| 组 | %s |' % ' | '.join('g%02d' % g for g in range(1, 11)), '|---|' + '---:|' * 10]
        for group in done:
            curve = {row['gen']: row for row in map(json.loads, (group / 'curve.jsonl').read_text().splitlines())} if (group / 'curve.jsonl').is_file() else {}
            lines.append('| %s | %s |' % (group.name, ' | '.join('%.0f%%' % (100 * curve[g]['wins'] / max(1, curve[g]['games'])) if g in curve else '—' for g in range(1, 11))))
        lines.append('')
    for group in done:
        if group_spec(group)['latents']:
            latent_section(group, lines, a.per_split)
            lines.append('')
    text = '\n'.join(lines) + '\n'
    Path(a.out).write_text(text)
    print(text)
    return 0


def mean_sd(values):
    values = [float(v) for v in values]
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else float('nan')


def mean_of(rows, key):
    """Mean of a descriptor over the episodes where it is defined (None when a game has no such frame)."""
    values = [row[key] for row in rows if row[key] is not None]
    return float(np.mean(values)) if values else float('nan')


if __name__ == '__main__':
    sys.exit(main())
