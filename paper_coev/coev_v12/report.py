"""V12 post-seal reporting. Preserve opening clusters and the two independent interventions."""
import csv
from collections import Counter

import numpy as np

from paper_coev.coev_v10.report import combined, holm
from paper_coev.coev_v5.ledger_env import read_journal

PRIMARY = ('D-A', 'D-B', 'D-C', 'D-r1')
COMMON = ('A', 'B', 'C', 'D', 'base', 'r1')
EXTRA = ('r2', 'old_only', 'add_only', 'drop1', 'drop2')
SKILLS = ('1', '2', '3')
HEADER = ('panel', 'seed', 'arm', 'case', 'sc2_seed', 'hash', 'won', 'length',
          'actions', 'cell', 'roster', *SKILLS, 'parallel_steps', 'job', 'spawn')
NAMES = {
    'A': '预定需求，与初始队友训练', 'B': '预定需求，与本组重排后的队友训练',
    'C': '反馈驱动需求，与初始队友训练', 'D': '反馈驱动需求，与本组重排后的队友训练',
    'base': '初始技能库', 'r1': '共同第一轮', 'r2': 'D 第二轮部署',
    'old_only': 'D 终版移除第三轮技能', 'add_only': 'D 第二轮部署仅加入第三轮技能',
    'drop1': 'D 终版移除第一轮技能', 'drop2': 'D 终版移除第二轮技能',
}
FACTOR = '(D-B)-(C-A)'
ROUTING = '(D-old_only)-(add_only-r2)'


def contrasts(outcomes, main):
    """Calculate paired differences before resampling. Double differences can be ±2."""
    pairs = [*PRIMARY, 'B-A', 'C-A', 'D-base', 'r1-base']
    if main:
        pairs.extend(['D-r2', 'D-add_only', 'D-old_only', 'old_only-r2', 'add_only-r2',
                      'D-drop1', 'D-drop2'])
    y = {arm: np.asarray(v, dtype=np.int16) for arm, v in outcomes.items()}
    shape = y['D'].shape
    if len(shape) != 2 or not all(shape) or any(v.shape != shape for v in y.values()):
        raise ValueError('expected aligned seed by opening matrices')
    deltas = {}
    for name in pairs:
        a, b = name.split('-')
        deltas[name] = y[a] - y[b]
    deltas[FACTOR] = deltas['D-B'] - deltas['C-A']
    if main:
        deltas[ROUTING] = deltas['D-old_only'] - deltas['add_only-r2']
    stats = {}
    for name, diff in deltas.items():
        out = combined(diff)
        out.update(net=int(diff.sum()), n=int(diff.size))
        if name in pairs:
            out.update(saved=int((diff > 0).sum()), lost=int((diff < 0).sum()))
        stats[name] = out
    if main:
        adjusted = holm({name: stats[name]['conditional_sign_flip_p'] for name in PRIMARY})
        for name, p in adjusted.items():
            stats[name]['holm_p'] = p
    return stats


def verdict(stats, chain):
    passed = {k: stats[k]['ci95_pp'][0] > 0 and stats[k]['holm_p'] < .05
              and stats[k]['positive'] >= 6 for k in PRIMARY}
    co_primary = all(passed.values())
    seeds = [s for s, rounds in chain.items() if rounds]
    return dict(primary_pass=passed, co_primary=co_primary, loop_seeds=seeds,
                supported=co_primary and len(seeds) >= 2)


def compact(rec, writer, panel, seed, arm, tag):
    """Stream full episode rows to the paired CSV while retaining only compact traces."""
    openings, hashes, steps, wins, prefixes = [], [], [], [], []
    parallel = 0
    for e in rec['episodes']:
        t = e['planner_telemetry']
        layout = e['spec_meta']['spawn_kind']
        counts = [t['skill_step_counts'].get(k, 0) for k in SKILLS]
        fingerprint = (e['case_id'], e['seed'], e['initial_state_hash'])
        openings.append((*fingerprint, t['opening_cell'], t['roster'], layout))
        hashes.append(t['actions_sha256'])
        wins.append(e['won'])
        steps.append(counts)
        parallel += int(t['parallel_steps'] > 0)
        if arm in ('old_only', 'r2'):
            prefixes.append([(frame['prefix'], frame['obs'], tuple(frame['roles']), tuple(frame['commands']))
                             for frame in t['trace'] if frame['commands']])
        writer.writerow([panel, seed, arm, *fingerprint, e['won'], e['ep_len'], t['actions_sha256'],
                         t['opening_cell'], t['roster'], *counts, t['parallel_steps'], tag, layout])
    if wins != rec['outcomes'] or sum(wins) != rec['wins']:
        raise ValueError('inconsistent terminal records ' + tag)
    return dict(openings=openings, hashes=np.array(hashes), steps=np.array(steps, dtype=np.int64),
                wins=np.array(wins, dtype=np.int16), parallel=parallel, prefixes=prefixes)


def assignment_changes(before, after):
    """Stop at the first different command or observation. Never count downstream state drift."""
    changed_roles = changed_actions = both = 0
    for x, y in zip(before, after, strict=True):
        assigned = False
        acted = False
        for a, b in zip(x, y):
            if a[:2] != b[:2]:
                break
            assigned |= a[2] != b[2]
            if a[3] != b[3]:
                acted = True
                break
        changed_roles += int(assigned)
        changed_actions += int(acted)
        both += int(assigned and acted)
    return dict(matched_role_change=changed_roles, matched_action_change=changed_actions,
                matched_both=both)


def activity(rows, main):
    d = rows['D']
    used = d['steps'] > 0
    changed = d['hashes'] != rows['base']['hashes']
    summary = dict(activated=int(used.any(axis=1).sum()), changed=int(changed.sum()),
                   parallel=d['parallel'], agent_steps={}, coactive={})
    for j, key in enumerate(SKILLS):
        summary[key] = int(used[:, j].sum())
        summary['agent_steps'][key] = int(d['steps'][:, j].sum())
        if j:
            summary['coactive'][key] = int((used[:, j] & used[:, j-1]).sum())
    summary['changed_vs_D'] = {k: int((d['hashes'] != r['hashes']).sum()) for k, r in rows.items()}
    if main:
        old, second = rows['old_only'], rows['r2']
        if old['steps'][:, 2].any() or second['steps'][:, 2].any():
            raise ValueError('third skill executed in an old-skill control')
        summary['old_only_vs_r2'] = dict(
            **assignment_changes(second['prefixes'], old['prefixes']),
            changed=int((old['hashes'] != second['hashes']).sum()),
            changed_active_set=int(np.any((old['steps'] > 0) != (second['steps'] > 0), axis=1).sum()),
            saved=int((old['wins'] > second['wins']).sum()), lost=int((old['wins'] < second['wins']).sum()))
    return summary


def evaluate_panel(panel, main, seeds, index, loader, writer):
    arms = (*COMMON, *EXTRA) if main else COMMON
    scores, usage, strata = {}, {}, {}
    groups = {k: [] for k in arms}
    reference = None
    if set(index) != set(map(str, seeds)):
        raise ValueError('incomplete training seeds')
    for seed in seeds:
        s = str(seed)
        tags = index[s]
        if set(tags) != set(arms):
            raise ValueError('unexpected or missing arms ' + panel + '/' + s)
        rows = {}
        for arm in arms:
            tag = tags[arm]
            # No full traces from a previous job remain in memory at the next load.
            item = compact(loader(tag), writer, panel, s, arm, tag)
            if reference is None:
                reference = item['openings']
            if item['openings'] != reference:
                raise ValueError('misaligned opening or domain ' + tag)
            rows[arm] = item
            groups[arm].append(item['wins'])
        scores[s] = {k: int(v['wins'].sum()) for k, v in rows.items()}
        usage[s] = activity(rows, main)
        for i, (_, _, _, cell, roster, layout) in enumerate(reference):
            d = int(rows['D']['wins'][i])
            for group in (layout, cell, roster, roster + '_' + layout):
                dest = strata.setdefault(group, {})
                for k in COMMON:
                    v = int(rows[k]['wins'][i])
                    dest.setdefault(k, Counter()).update(n=1, wins=v, saved=int(d > v), lost=int(d < v))
    return dict(n=len(reference)*len(seeds), scores=scores, usage=usage, strata=strata,
                totals={k: int(np.sum(v)) for k, v in groups.items()}, stats=contrasts(groups, main))


def process_rows(rounds, usage):
    """The two skills may execute on different openings. Also disclose same-game coverage."""
    chain = []
    for i, row in enumerate(rounds, 1):
        key = str(i)
        row['test_active'] = usage[key]
        row['previous_test_active'] = usage[str(i-1)] if i > 1 else 0
        row['both_same_game'] = usage['coactive'].get(key, 0)
        row['loop'] = (i > 1 and row['different_spec'] and row['retained_previous_agent_steps'] > 0
                       and row['test_active'] > 0 and row['previous_test_active'] > 0
                       and not row.get('stats',{}).get('inactive') and not rounds[i-2].get('stats',{}).get('inactive'))
        if row['loop']:
            chain.append(i)
    redeploy = dict(usage['old_only_vs_r2'], old_plan_changed=rounds[-1]['old_plan_changed'])
    redeploy['behavior_changed'] = redeploy['old_plan_changed'] and redeploy['changed'] > 0
    return chain, redeploy


def mechanism(d, read, loader):
    from .common import require
    from .contracts import executable, retain

    pre = read(d/'precommit.json')
    rows = []
    for i, key in enumerate(SKILLS, 1):
        h = read(d/f'D_plan{i}.json')['history']
        job = read(d/f'D_r{i}_job.json')['training']
        require(h['skill'] == key, 'round mismatch')
        task = job['lib'][key]['task']
        stats = loader(job['tag'])['stats']
        old = retain(h['plan'], ''.join(SKILLS[:i-1]))
        baseline = executable(pre[i-1])
        actual = executable(task)
        fields = sorted(k for k in set(actual) | set(baseline)
                        if k not in actual or k not in baseline or actual[k] != baseline[k])
        rows.append(dict(h, task=task, stats=stats, train_job=job['tag'], precommit=baseline,
                         executable=actual, changed_fields=fields, different_spec=bool(fields),
                         old_plan_changed=old != h['previous'],
                         retained_previous_agent_steps=stats.get('retained_'+str(i-1), 0),
                         current_after_previous_frames=stats.get('after_'+str(i-1), 0),
                         parallel_with_previous_frames=stats.get('parallel_'+str(i-1), 0)))
    return rows


def check_index(lock, panels):
    """Every declared test job must be used under its own panel and seed."""
    jobs = {j['tag']: j for j in lock['jobs']}
    if len(jobs) != len(lock['jobs']) or set(lock['index']) != set(panels):
        raise ValueError('test ledger mismatch')
    seen = set()
    for panel, index in lock['index'].items():
        for seed, mapping in index.items():
            for tag in mapping.values():
                j = jobs[tag]
                if j['kind'] != 'test' or j['panel'] != panel or str(j['seed']) != seed:
                    raise ValueError('wrong test job ' + tag)
                seen.add(tag)
    if seen != set(jobs):
        raise ValueError('unused test job')


def check_plans(lock, seeds, read, run_dir, base_model):
    """An index may alias identical jobs, but cannot swap arms within one seed."""
    from .contracts import selected

    jobs = {j['tag']: j for j in lock['jobs']}
    for seed in seeds:
        plans = read(run_dir(seed)/'plans.json')
        base = base_model(seed)
        for panel in lock['index'].values():
            for arm, tag in panel[str(seed)].items():
                binding = plans[arm]
                job = jobs[tag]
                used = {k: binding['lib'][k] for k in selected(binding['plan'])}
                if job['base'] != base or job['plan'] != binding['plan'] or job['lib'] != used:
                    raise ValueError(f'wrong frozen policy for {seed}/{arm}')


def summarize():
    from .common import DIR, STARTS, read, sha, digest, require, run_dir
    from .panels import MAIN, TEST
    from .seal import audit_dev, audit_records, result
    from .study import path, base_model

    lock = read(DIR/'test_lock.json')
    done = read(DIR/'tests_complete.json')
    require(done == dict(n=len(lock['jobs']), sha=sha(DIR/'test_lock.json'))
            and lock['code_sha'] == sha(DIR/'study.sha256')
            and lock['dev_sha'] == sha(DIR/'dev_audit.json'), 'not fully sealed')
    check_index(lock, TEST)
    dev = audit_dev()
    require(digest(dev) == digest(read(DIR/'dev_audit.json')), 'development changed')
    check_plans(lock, STARTS, read, run_dir, base_model)
    tests = audit_records(lock['jobs'], set())
    panels = {}
    with (DIR/'paired.pending').open('w', newline='', encoding='utf8') as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        for panel in TEST:
            panels[panel] = evaluate_panel(panel, panel == MAIN, STARTS, lock['index'][panel], result, writer)
    main = panels[MAIN]
    rows, chain, changed = {}, {}, {}
    for seed in STARTS:
        s = str(seed)
        rows[s] = mechanism(path(seed), read, result)
        chain[s], changed[s] = process_rows(rows[s], main['usage'][s])
    physical = Counter()
    unfinished = []
    for file in sorted(DIR.rglob('*.steps')):
        try:
            physical.update(read_journal(file))
        except RuntimeError:
            unfinished.append(str(file))
    (DIR/'paired.pending').replace(DIR/'paired.csv')
    return dict(panels=panels, main=MAIN, secondary=TEST[1], seeds=list(map(str, STARTS)),
                chain=chain, mechanisms=rows, redeploy=changed, tests=tests, costs=dev['costs'],
                llm_calls=len(dev['calls']), unreported=sum(v['reported'] is None for v in dev['calls'].values()),
                physical_including_preflight=physical, incomplete_journals=unfinished, lock_sha=done['sha'],
                **verdict(main['stats'], chain))


def report(d):
    m = d['panels'][d['main']]
    secondary = d['panels'][d['secondary']]
    seeds = d['seeds']
    compared = m['stats']['D-A']
    if d['supported']:
        conclusion = '主比较与反馈链判据均通过，支持本任务和预算下的三轮双向协同收益。'
    elif d['co_primary']:
        conclusion = '四项胜率比较通过，但未在至少两个训练种子上确认反馈链，协同机制证据不足。'
    else:
        conclusion = '四项主比较未全部通过，尚不能主张三轮双向协同具有稳定收益。'

    def rate(panel, arm):
        wins, n = panel['totals'][arm], panel['n']
        return f'{wins}/{n}（{100*wins/n:.2f}%）'

    def interval(x):
        lo, hi = x['ci95_pp']
        return f'[{lo:+.2f}, {hi:+.2f}]'

    lines = [
        '# BiCoSkill V12 神族 5v5 三轮协同实验', '', f'**{conclusion}**', '',
        f"自然开局中，完整方法 D 获胜 {rate(m, 'D')}，预定对照 A 获胜 {rate(m, 'A')}。"
        f"同开局配对救回 {compared['saved']} 局，丢掉 {compared['lost']} 局，"
        f"净胜局差 {compared['net']:+d}，胜率差 {compared['mean_pp']:+.2f} 个百分点，"
        f"交叉重采样 95% 区间为 {interval(compared)} 个百分点。", '',
        '## 各组整局结果', '',
        '同一批 512 个自然开局各由八套独立训练结果执行。另用 256 个指定阵容开局复验。两批分开计分。'
        '表中的初始队友或重排队友指训练新技能时搭配的执行策略。', '',
        '| 组别 | 条件 | 自然开局 | 指定阵容 |', '|---|---|---:|---:|',
    ]
    for arm in COMMON:
        lines.append(f"| {arm} | {NAMES[arm]} | {rate(m, arm)} | {rate(secondary, arm)} |")
    lines += ['', '## 四项主比较', '',
              '比较 D 和 A 衡量完整方案的总差异。比较 D 和 B 检查引入反馈选题的收益。'
              '比较 D 和 C 检查引入已重排队友共同训练的收益。两组各自的后续训练和部署决策也会随干预变化。'
              '比较 D 和 r1 检查共同第一轮之后是否继续获益。', '',
              '| 比较 | 救回 / 丢掉 | 胜率差，百分点 | 95% 区间 | 正收益种子 | Holm p | 按种子置换 p | 判据 |',
              '|---|---:|---:|---|---:|---:|---:|---|']
    for k in PRIMARY:
        v = m['stats'][k]
        passed = '通过' if d['primary_pass'][k] else '未通过'
        lines.append(f"| {k} | {v['saved']} / {v['lost']} | {v['mean_pp']:+.2f} | {interval(v)} | "
                     f"{v['positive']}/{len(seeds)} | {v['holm_p']:.5g} | {v['seed_sign_p']:.5g} | {passed} |")
    lines += ['', '每项都需要区间下界高于零、至少六个种子正收益且 Holm 校正 p 小于 0.05。'
              '同时对种子和开局交叉重采样 50,000 次。置换检验固定这批训练产物，将同一开局的八条记录一起翻转。'
              '按种子置换的 p 值供敏感性分析。', '',
              '| 训练种子 | A 胜 | B 胜 | C 胜 | D 胜 | 初始库胜 | 第一轮胜 | D−A | D−B | D−C | D−r1 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in seeds:
        scores = m['scores'][s]
        lines.append('| ' + s + ' | ' + ' | '.join([str(scores[k]) for k in COMMON]
                     + [f"{scores['D']-scores[k]:+d}" for k in ('A', 'B', 'C', 'r1')]) + ' |')

    lines += ['', '## 训练与部署的补充诊断', '',
              'B−A 和 C−A 各改变一个训练条件。第一项双差检查反馈选题的收益是否随着训练队友变化。'
              '第二项双差比较按原合同优先接入与终版重排下的增量，两者可能同时改变新旧技能的分工、优先级和时机。'
              '双差的单位为百分点。它是两个配对差的差值，无法直接解释成救回或丢掉的局数。'
              '这些诊断不参与主判定。', '',
              '| 部署 | 说明 | 自然开局 |', '|---|---|---:|']
    for arm in EXTRA:
        lines.append(f'| {arm} | {NAMES[arm]} | {rate(m, arm)} |')
    lines += ['', '| 比较 | 救回 / 丢掉 | 差值，百分点 | 95% 区间 | 正收益种子 |',
              '|---|---:|---:|---|---:|']
    for k, v in m['stats'].items():
        if k in PRIMARY:
            continue
        games = f"{v['saved']} / {v['lost']}" if 'saved' in v else '—'
        lines.append(f"| {k} | {games} | {v['mean_pp']:+.2f} | {interval(v)} | {v['positive']}/{len(seeds)} |")

    lines += ['', '## 从反馈到实际执行', '',
              f"共有 {len(d['loop_seeds'])}/{len(seeds)} 个种子出现至少一条反馈链，预设要求至少两个不同种子。"
              '在 D 组，当前轮的可执行任务必须不同于预定任务，训练中上一轮技能实际参与，'
              '两个技能都须有实际训练更新，且均在终版自然盲测中被调用。表中另列两项在同一局出现的局数。'
              '过程证据只说明发生过反馈和执行，不能单独证明胜率提升。', '',
              '| 种子 | 轮次 | 相对预定的执行字段变化 | 训练中上轮技能的单位步 | 上轮调用局 | 本轮调用局 | 同局出现 | 反馈链 |',
              '|---|---:|---|---:|---:|---:|---:|---|']
    for s in seeds:
        for i, row in enumerate(d['mechanisms'][s][1:], 2):
            fields = '、'.join(row['changed_fields']) or '无'
            lines.append(f"| {s} | {i} | {fields} | {row['retained_previous_agent_steps']} | "
                         f"{row['previous_test_active']} | {row['test_active']} | {row['both_same_game']} | "
                         f"{'是' if row['loop'] else '否'} |")
    lines += ['', '### 第三轮是否改变旧技能协作', '',
              '比较 old_only 与 r2，两边都关闭第三轮技能，保留各自对旧技能的部署。'
              '整局动作差异按指令序列哈希核对。同状态分工变化只统计双方公开观察、可用动作与此前指令'
              '仍一致时出现的技能分配差异。任一方指令首次改变后停止逐帧比较。', '',
              '| 种子 | 旧技能部署改变 | 同状态分工变化局 | 整局动作改变局 | 救回 / 丢掉 | D 多技能并行局 |',
              '|---|---|---:|---:|---:|---:|']
    for s in seeds:
        v = d['redeploy'][s]
        lines.append(f"| {s} | {'是' if v['old_plan_changed'] else '否'} | {v['matched_role_change']} | "
                     f"{v['changed']} | {v['saved']} / {v['lost']} | {m['usage'][s]['parallel']} |")
    lines += ['', '## 指定阵容复验', '',
              '随机生成的镜像阵容，每组 64 个开局。每个开局有八套训练结果。', '',
              '| 阵容与出生布局 | A 胜 | B 胜 | C 胜 | D 胜 | 初始库胜 | 第一轮胜 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for roster in ('2s3z', '3s2z'):
        for layout in ('reflect', 'surrounded'):
            name = roster + '_' + layout
            v = secondary['strata'][name]
            lines.append('| ' + name + ' | ' + ' | '.join(f"{v[a]['wins']}/{v[a]['n']}" for a in COMMON) + ' |')
    costs = d['costs'][seeds[0]]['D']
    lines += ['', '## 审计范围', '',
              f"四个训练组的每个种子均计入 {costs['steps']:,} 个原生环境步，"
              f"含共用初始技能库的 450,000 步。每组每种子分配 {costs['dev_games']:,} 局开发评估，"
              '实际对局时长和模型输入输出长度随策略而异。', '',
              f"共核验 {len(d['tests'])} 个独立测试任务，实际运行 {sum(v['n'] for v in d['tests'].values()):,} 局。"
              '完全相同的评估作业共用回执，逐局表保留全部逻辑对照。'
              f"有效规划请求 {d['llm_calls']} 次，其中 {d['unreported']} 次未回显后端型号，"
              '这些调用只能确认请求配置。'
              f"全目录中有 {len(d['incomplete_journals'])} 份未完成的原生步账本。", '',
              '[方法](METHOD.md) · [逐局记录](paired.csv) · [统计结果与训练成本](results.json) · '
              '[开发审计](dev_audit.json) · [封存清单](test_lock.json)']
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    from .common import DIR, exact
    data = summarize()
    text = report(data)
    exact(DIR/'results.json', data)
    (DIR/'V12_REPORT.md').write_text(text, encoding='utf8')
    print(text)
