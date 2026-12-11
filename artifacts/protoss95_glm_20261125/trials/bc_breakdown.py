"""Where does an imitation checkpoint agree with G? Offline, on the pure-G games of an rl_v3/evaluate.py run.

  bc_breakdown.py <model.npz> <evaluation root> [--md out.md] [--title TEXT]

For every beat of every G game (fresh openings, so the frames are on-distribution) the exported policy is run
greedily with its own recurrent state, and its orders are compared with G's orders. Schema-3 checkpoints also
carry the critic's recurrent state and need the edge features; for records written before Schema 3 those are
derived with rl_v3's own geometry_features, as rl_v3 does when it upgrades a cached shard.
Agreement is broken down by beat, by what G ordered, by unit type, by phase (in contact = some living ally has a
legal attack) and by the combinations of the last three. Nothing is played and nothing under rl_v3/ is modified.
"""
import collections
import sys
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parent.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(STUDY))
from rl_v3.features import geometry_features  # noqa: E402
from rl_v3.numpy_inference import NumpyPolicy  # noqa: E402

KEYS = ('allies', 'enemies', 'summary', 'global', 'legal', 'alive', 'enemy_mask', 'reset', 'valid', 'roles',
        'prev_base_action', 'prev_exec_action', 'enemy_roles', 'protected_mask')
GEOMETRY = ('allies', 'enemies', 'alive', 'enemy_mask', 'legal', 'global')
TYPES = {0: '狂热者', 1: '追猎者', 2: '巨像'}
CLASSES = ('攻击', '停', '移动')
BEATS = [('第 1 拍', 0, 0), ('第 2 拍', 1, 1), ('第 3–4 拍', 2, 3), ('第 5–6 拍', 4, 5), ('第 7–10 拍', 6, 10), ('第 11–20 拍', 11, 20), ('第 21 拍以后', 21, 999)]


def class_of(a):
    return '攻击' if a >= 6 else '停' if a == 1 else '移动' if 2 <= a <= 5 else '其他'


def main():
    args = sys.argv[1:]
    policy = NumpyPolicy.load(args[0])
    schema = int(policy.metadata.get('version', 0))
    root = Path(args[1])
    md = args[args.index('--md') + 1] if '--md' in args else 'bc_breakdown.md'
    title = args[args.index('--title') + 1] if '--title' in args else Path(args[0]).parent.name
    n, ok = collections.Counter(), collections.Counter()
    joint_n, joint_ok = collections.Counter(), collections.Counter()
    games = sorted(root.glob('p*/pair*/g/episode.npz'))
    for path in games:
        with np.load(path) as z:
            data = {k: z[k] for k in KEYS if k in z.files}
            base, alive, legal, allies = z['base_action'], z['alive'], z['legal'], z['allies']
        hidden = critic_hidden = None
        for t in range(len(base)):
            frame = {k: v[t:t + 1] for k, v in data.items()}
            if schema >= 3:
                frame.update(geometry_features({k: frame[k] for k in GEOMETRY}))
                out = policy.step(frame, hidden, critic_hidden=critic_hidden)
                critic_hidden = out.get('final_critic_hidden')
            else:
                out = policy.step(frame, hidden)
            hidden = out['hidden']
            logits = out['logits'][0].astype('float64').copy()
            logits[~legal[t]] = -1e18
            pick = logits.argmax(-1)
            contact = bool(legal[t][:, 6:].any())
            phase = '交战期' if contact else '集结期'
            bucket = next(name for name, lo, hi in BEATS if lo <= t <= hi)
            live = np.flatnonzero(alive[t])
            whole = bool((pick[live] == base[t][live]).all())
            for key in (bucket, '合计'):
                joint_n[key] += 1
                joint_ok[key] += whole
            for u in live:
                kind = TYPES[int(np.argmax(allies[t, u, :3]))]
                hit = bool(pick[u] == base[t][u])
                for key in (('G 命令', class_of(int(base[t, u]))), ('阶段', phase), ('阶段×G 命令', phase + ' ' + class_of(int(base[t, u]))),
                            ('兵种', kind), ('兵种×G 命令', kind + ' ' + class_of(int(base[t, u]))), ('合计', '全部')):
                    n[key] += 1
                    ok[key] += hit
    pct = lambda key: 100. * ok[key] / max(1, n[key])
    joint = lambda key: 100. * joint_ok[key] / max(1, joint_n[key])
    lines = ['# %s：在 %d 局纯 G 对局上与 G 的一致率（离线，新开局，schema %d）' % (title, len(games), schema), '',
             '模型 `%s`；对局来自 `%s`。每一拍把模型自己的循环状态（新架构连同 Critic 的）传下去，取合法动作里分值最高者，与 G 的命令比较。' % (args[0], root), '',
             '## 关键指标', '',
             '| 指标 | 一致率 | 单位·拍 |', '|---|---:|---:|',
             '| 总单兵一致率 | %.1f%% | %d |' % (pct(('合计', '全部')), n[('合计', '全部')]),
             '| 移动命令一致率 | %.1f%% | %d |' % (pct(('G 命令', '移动')), n[('G 命令', '移动')]),
             '| 交战期的移动命令一致率 | %.1f%% | %d |' % (pct(('阶段×G 命令', '交战期 移动')), n[('阶段×G 命令', '交战期 移动')]),
             '| 第 1 拍 5 人联合一致率 | %.1f%% | %d 拍 |' % (joint('第 1 拍'), joint_n['第 1 拍']),
             '| 巨像的移动命令一致率 | %.1f%% | %d |' % (pct(('兵种×G 命令', '巨像 移动')), n[('兵种×G 命令', '巨像 移动')]),
             '| 整拍 5 人全对率（全部拍） | %.1f%% | %d 拍 |' % (joint('合计'), joint_n['合计']), '']
    out = lines
    out += ['## 按拍序号', '', '| 拍 | 单位·拍 | 单兵一致率 | 整拍 5 人全对 |', '|---|---:|---:|---:|']
    out += ['| %s | %d | %.1f%% | %.1f%% |' % (name, n[(name, '全部')], pct((name, '全部')), joint(name)) for name, _, _ in BEATS + [('合计', 0, 0)]]
    for title2, key, order in (('按 G 的命令', 'G 命令', CLASSES), ('按阶段', '阶段', ('集结期', '交战期')),
                               ('按兵种', '兵种', ('狂热者', '追猎者', '巨像')),
                               ('按阶段和 G 的命令', '阶段×G 命令', ('集结期 停', '集结期 移动', '集结期 攻击', '交战期 停', '交战期 移动', '交战期 攻击')),
                               ('按兵种和 G 的命令', '兵种×G 命令', tuple('%s %s' % (k, c) for k in ('狂热者', '追猎者', '巨像') for c in CLASSES))):
        out += ['', '## ' + title2, '', '| 类别 | 单位·拍 | 一致率 |', '|---|---:|---:|']
        out += ['| %s | %d | %.1f%% |' % (k, n[(key, k)], pct((key, k))) for k in order if n[(key, k)]]
    text = '\n'.join(out) + '\n'
    Path(md).write_text(text)
    print(text)


if __name__ == '__main__':
    main()
