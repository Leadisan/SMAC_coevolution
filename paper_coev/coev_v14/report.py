"""V14 sealed readout. Prespecified training comparisons and separate deployment probes."""
import csv
from collections import Counter

import numpy as np

from paper_coev.coev_v10.report import combined, holm
from paper_coev.coev_v5.ledger_env import read_journal

PRIMARY = ('D-A', 'D-B', 'D-C', 'D-r1')
COMMON = ('A', 'B', 'C', 'D', 'base', 'r1')
PROBES = (2, 3)
EXTRA = ('r2', 'old_only', 'add_only', 'drop1', 'drop2',
         *(f'probe{r}_{k}' for r in PROBES for k in ('add', 'edit', 'both')),
         *(f'{k}{r}' for r in PROBES for k in ('tree', 'constant', 'direct')))
SKILLS = ('1', '2', '3')
HEADER = ('panel', 'seed', 'arm', 'case', 'sc2_seed', 'hash', 'won', 'length',
          'actions', 'cell', 'roster', *SKILLS, 'parallel_steps', 'job', 'spawn')
NAMES = {
    'A': '预定候选，两轮均与基础库训练', 'B': '预定候选，与 r1 及 B 的练习部署训练',
    'C': '共享 D 的反馈候选，两轮均与基础库训练', 'D': '反馈候选，与 r1 及 D 的练习部署训练',
    'base': '冻结基础库', 'r1': '共同起点，含继承的 V11 开局技能', 'r2': 'D 第二轮正式部署',
    'old_only': 'D 终版移除第三轮技能', 'add_only': 'D 第二轮部署仅加入第三轮技能',
    'drop1': 'D 终版移除继承的开局技能', 'drop2': 'D 终版移除第二轮技能',
    **{f'probe{r}_{k}': f'第 {r} 轮检验，{label}' for r in PROBES for k, label in
       [('add', '原分工加入新技能'), ('edit', '只重排旧技能'), ('both', '重排后加入新技能')]},
    **{f'{k}{r}': f'第 {r} 轮，{label}' for r in PROBES for k, label in
       [('tree', '决策树选模式'), ('constant', '开发集最优固定模式'), ('direct', '按原规则直接调用')]},
}
FACTOR = '(D-B)-(C-A)'
ROUTING = '(D-old_only)-(add_only-r2)'
PROBE_DID = {r: f'(probe{r}_both-probe{r}_edit)-(probe{r}_add-r{r-1})' for r in PROBES}


def contrasts(outcomes, main):
    """Calculate paired differences before resampling. Double differences can be ±2."""
    pairs = [*PRIMARY, 'B-A', 'C-A', 'D-base', 'r1-base']
    if main:
        pairs.extend(['D-r2', 'r2-r1', 'D-add_only', 'D-old_only', 'old_only-r2', 'add_only-r2',
                      'D-drop1', 'D-drop2'])
        for r in PROBES:
            p, prior = f'probe{r}', f'r{r-1}'
            pairs.extend([f'{p}_both-{p}_add', f'{p}_edit-{prior}',
                          f'{p}_both-{p}_edit', f'{p}_add-{prior}',
                          f'tree{r}-constant{r}', f'tree{r}-direct{r}'])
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
        for r in PROBES:
            p = f'probe{r}'
            deltas[PROBE_DID[r]] = deltas[f'{p}_both-{p}_edit'] - deltas[f'{p}_add-r{r-1}']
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
    seeds = [s for s, rounds in chain.items() if 3 in rounds]
    return dict(primary_pass=passed, co_primary=co_primary, loop_seeds=seeds,
                supported=co_primary and len(seeds) >= 2)


def compact(rec, writer, panel, seed, arm, tag):
    """Stream full episode rows to the paired CSV while retaining only compact traces."""
    openings, hashes, steps, wins, prefixes = [], [], [], [], []
    parallel = 0
    first_mode = Counter()
    entries = []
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
        if arm.startswith(('tree','constant','direct')):
            key=arm[-1]
            entry=None
            for i,frame in enumerate(t['trace']):
                if key in frame['roles']:
                    members=tuple(j for j,k in enumerate(frame['roles']) if k==key)
                    goals=frame.get('meta',{}).get('targets',[-1]*5)
                    entry=(i,members,tuple(goals[j] for j in members),frame['prefix'],frame['obs'])
                    break
            entries.append(entry)
        if arm.startswith('tree'):
            for f in t['trace']:
                assignment = f.get('meta', {}).get('routing', {}).get(arm[-1])
                if assignment is not None and 'mode' in assignment:
                    first_mode[str(assignment['mode'])] += 1
                    break
        if arm in ('old_only', 'r2') or arm.startswith('probe') and not arm.endswith('_edit'):
            prefixes.append([(frame['prefix'], frame['obs'], tuple(frame['roles']), tuple(frame['commands']))
                             for frame in t['trace'] if frame['commands']])
        writer.writerow([panel, seed, arm, *fingerprint, e['won'], e['ep_len'], t['actions_sha256'],
                         t['opening_cell'], t['roster'], *counts, t['parallel_steps'], tag, layout])
    if wins != rec['outcomes'] or sum(wins) != rec['wins']:
        raise ValueError('inconsistent terminal records ' + tag)
    return dict(openings=openings, hashes=np.array(hashes), steps=np.array(steps, dtype=np.int64),
                wins=np.array(wins, dtype=np.int16), parallel=parallel, prefixes=prefixes,
                first_mode=dict(first_mode), entries=entries)


def assignment_changes(before, after, oldkeys=None):
    """Both events must affect one unit on the first frame with unequal commands."""
    changed_roles = changed_actions = both = 0
    for x, y in zip(before, after, strict=True):
        assigned = False
        acted = simultaneous = False
        for a, b in zip(x, y):
            if a[:2] != b[:2]:
                break
            role_changed = [u != v and (oldkeys is None or u in oldkeys or v in oldkeys)
                            for u, v in zip(a[2], b[2], strict=True)]
            assigned |= any(role_changed)
            if a[3] != b[3]:
                acted = True
                simultaneous = any(changed and u != v
                                   for changed, u, v in zip(role_changed, a[3], b[3], strict=True))
                break
        changed_roles += int(assigned)
        changed_actions += int(acted)
        both += int(simultaneous)
    return dict(matched_role_change=changed_roles, matched_action_change=changed_actions,
                matched_both=both)


def entry_changes(tree, reference, label):
    counts = Counter()
    for a,b in zip(tree['entries'],reference['entries'],strict=True):
        if a is None or b is None:
            counts['used']+=int(a!=b)
        elif a[0]!=b[0]:
            counts['when']+=1
        elif a[3:]==b[3:]:
            counts['who']+=int(a[1]!=b[1])
            counts['hint']+=int(a[1]==b[1] and a[2]!=b[2])
        else:
            counts['unmatched']+=1
    return {k+'_'+label:counts[k] for k in ('used','when','who','hint','unmatched')}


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
            **assignment_changes(second['prefixes'], old['prefixes'], SKILLS[:2]),
            changed=int((old['hashes'] != second['hashes']).sum()),
            changed_active_set=int(np.any((old['steps'] > 0) != (second['steps'] > 0), axis=1).sum()),
            saved=int((old['wins'] > second['wins']).sum()), lost=int((old['wins'] < second['wins']).sum()))
        summary['probes'] = {}
        summary['routing'] = {}
        for r in PROBES:
            p = f'probe{r}'
            oldkeys = SKILLS[:r-1]
            add, both = rows[p+'_add'], rows[p+'_both']
            if rows[p+'_edit']['steps'][:, r-1:].any() or rows[f'r{r-1}']['steps'][:, r-1:].any():
                raise ValueError('new option used in absent-new control')
            summary['probes'][str(r)] = dict(
                **assignment_changes(add['prefixes'], both['prefixes'], oldkeys),
                changed=int((add['hashes'] != both['hashes']).sum()),
                saved=int((both['wins'] > add['wins']).sum()),
                lost=int((both['wins'] < add['wins']).sum()),
                new_in_add=int((add['steps'][:, r-1] > 0).sum()),
                new_in_both=int((both['steps'][:, r-1] > 0).sum()),
                new_and_old_in_both=int(((both['steps'][:, r-1] > 0)
                                         & (both['steps'][:, :r-1] > 0).any(axis=1)).sum()))
            tree = rows[f'tree{r}']
            summary['routing'][str(r)] = dict(
                **entry_changes(tree,rows[f'constant{r}'],'constant'),
                **entry_changes(tree,rows[f'direct{r}'],'direct'),
                multi_mode=int(len(tree['first_mode'])>1),
                first_mode=tree['first_mode'], no_mode=len(tree['wins'])-sum(tree['first_mode'].values()),
                changed_vs_constant=int((tree['hashes'] != rows[f'constant{r}']['hashes']).sum()),
                changed_vs_direct=int((tree['hashes'] != rows[f'direct{r}']['hashes']).sum()))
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
    """Score the complete feedback chain on D's final deployment, excluding probes."""
    if [r['skill'] for r in rounds] != ['2', '3']:
        raise ValueError('missing round two or three')
    redeploy = dict(usage['old_only_vs_r2'], old_plan_changed=rounds[-1]['old_plan_changed'])
    redeploy['behavior_changed'] = redeploy['old_plan_changed'] and redeploy['matched_both'] > 0
    for row in rounds:
        key = row['skill']
        row['test_active'] = usage[key]
        row['previous_test_active'] = usage[str(int(key)-1)]
        row['both_same_game'] = usage['coactive'][key]
        row['loop'] = (key == '3' and row['different_spec'] and row['retained_previous_agent_steps'] > 0
                       and row['training_same_game'] > 0
                       and row['both_same_game'] > 0 and row['test_active'] > 0 and row['previous_test_active'] > 0
                       and redeploy['behavior_changed']
                       and all(r['stats']['updates'] > 0 and not r['stats']['inactive'] for r in rounds))
    return ([3] if rounds[-1]['loop'] else []), redeploy


def mechanism(d, read, loader):
    from .common import require
    from .contracts import executable, retain

    pre = read(d/'precommit.json')
    rows = []
    for i in PROBES:
        key = str(i)
        h = read(d/f'D_plan{i}.json')['history']
        entry = read(d/f'D_r{i}_job.json')
        chosen = entry['chosen']
        job = entry['training']
        pilots = entry['pilots']
        require(h['skill'] == key and chosen in ('a', 'b'), 'round mismatch')
        task = job['lib'][key]['task']
        require(task == pilots[chosen]['lib'][key]['task'], 'selected task changed after pilot')
        # Only steps of the policy actually continued count toward the mechanism.
        # Both pilot runs, including the unselected pilot, count toward the budget.
        receipts = [loader(j['tag']) for j in (pilots[chosen], job)]
        segments = [rec['stats'] for rec in receipts]
        previous_key = str(i-1)
        contacts = [e for rec in receipts for e in rec['archive']['episodes']
                    if key in e['entries'] and previous_key in e['entries']]
        cuts = sum(e['win'] is None for e in contacts)
        stats = Counter()
        for part in segments:
            stats.update(part)
        stats['inactive'] = int(all(part['inactive'] for part in segments))
        old = retain(h['plan'], ''.join(SKILLS[:i-1]))
        baseline = {a: executable(pre[key][a]) for a in ('a', 'b')}
        actual = executable(task)
        fields = {a: sorted(k for k in actual if actual[k] != b[k]) for a, b in baseline.items()}
        partners = h['previous'] if i == 2 else rows[0]['practice_plan']
        require(job['plan'][len(task['rules']):] == partners, 'wrong D training partners')
        if i == 3:
            require(h['previous'] == rows[0]['plan'], 'D evaluation must use formal round two')
        rows.append(dict(h, task=task, stats=dict(stats), segments=segments, train_job=job['tag'],
                         chosen=chosen, pilots={k: j['tag'] for k, j in pilots.items()},
                         precommit=baseline, executable=actual, changed_fields=fields,
                         different_spec=all(fields.values()), old_plan_changed=old != h['previous'],
                         training_partners=partners, training_same_game=len(contacts),
                         training_same_complete=len(contacts)-cuts, training_same_cut=cuts,
                         retained_previous_agent_steps=stats['retained_'+previous_key],
                         current_after_previous_frames=stats['after_'+previous_key],
                         parallel_with_previous_frames=stats['parallel_'+previous_key]))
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


def check_probes(plans):
    """The 2×2 probes share exact learned weights and the ordered new insertion."""
    from .contracts import retain, selected
    full = plans['D']
    if retain(full['plan'], '12') != plans['old_only']['plan']:
        raise ValueError('old_only must remove the third skill only')
    for r in PROBES:
        add, edit, both = [plans[f'probe{r}_{k}'] for k in ('add', 'edit', 'both')]
        before = plans[f'r{r-1}']
        insert = retain(add['plan'], str(r))
        if (not insert or insert + before['plan'] != add['plan']
                or insert + edit['plan'] != both['plan']
                or any(int(k) >= r for p in (before, edit) for k in selected(p['plan']))):
            raise ValueError(f'inconsistent insertion in round {r}')
        for binding in (add, edit, both, before):
            for k in set(selected(binding['plan'])) | {'1'}:
                if binding['lib'][k] != full['lib'][k]:
                    raise ValueError(f'probe changed an actor in round {r}')
        tree = plans[f'tree{r}']
        overlay = retain(tree['plan'], str(r))
        if not overlay or overlay + before['plan'] != tree['plan']:
            raise ValueError(f'router probe changed prior deployment in round {r}')
        for mode in ('tree', 'constant', 'direct'):
            binding = plans[f'{mode}{r}']
            if binding['plan'] != tree['plan']:
                raise ValueError(f'router probe changed rules in round {r}')
            for k in set(selected(tree['plan'])) | {'1'}:
                actor = dict(binding['lib'][k])
                expected = dict(full['lib'][k])
                if k == str(r):
                    actor.pop('router', None)
                    expected.pop('router', None)
                if actor != expected:
                    raise ValueError(f'router probe changed an actor in round {r}')


def check_plans(lock, seeds, read, run_dir, base_model):
    """An index may alias identical jobs, but cannot swap arms within one seed."""
    from .contracts import selected

    jobs = {j['tag']: j for j in lock['jobs']}
    for seed in seeds:
        plans = read(run_dir(seed)/'plans.json')
        if 'D' in plans:
            check_probes(plans)
        base = base_model(seed)
        for panel in lock['index'].values():
            for arm, tag in panel[str(seed)].items():
                binding = plans[arm]
                job = jobs[tag]
                used = {k: binding['lib'][k] for k in selected(binding['plan'])}
                if 'legacy' in binding['lib'].get('1', {}):
                    used['1'] = binding['lib']['1']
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
        conclusion = '主比较与反馈链判据均通过，支持在共享开局技能和本次预算下继续双向协同学习的收益。'
    elif d['co_primary']:
        conclusion = '四项胜率比较通过，但未在至少两个训练种子上确认反馈链，协同机制证据不足。'
    else:
        conclusion = '四项主比较未全部通过，尚不能主张双向协同具有稳定收益。'

    def rate(panel, arm):
        wins, n = panel['totals'][arm], panel['n']
        return f'{wins}/{n}（{100*wins/n:.2f}%）'

    def interval(x):
        lo, hi = x['ci95_pp']
        return f'[{lo:+.2f}, {hi:+.2f}]'

    lines = [
        '# BiCoSkill V14 神族 5v5 共享起点与两轮技能探索', '', f'**{conclusion}**', '',
        f"自然开局中，完整方法 D 获胜 {rate(m, 'D')}，预定对照 A 获胜 {rate(m, 'A')}。"
        f"同开局配对救回 {compared['saved']} 局，丢掉 {compared['lost']} 局，"
        f"净胜局差 {compared['net']:+d}，胜率差 {compared['mean_pp']:+.2f} 个百分点，"
        f"交叉重采样 95% 区间为 {interval(compared)} 个百分点。", '',
        '## 各组整局结果', '',
        '同一批 512 个自然开局各由八套独立训练结果执行。另用 256 个指定阵容开局复验。两批分开计分。'
        '各组共享相同经验提示、基础技能库和对应种子的 V11 第一轮开局策略。'
        '从基础库到 r1 的差异归于继承策略及其部署。', '',
        'A、B 根据基础库轨迹提前锁定两轮训练候选。C、D 共用 D 的反馈候选。第二轮依据基础库加入开局技能后的变化，'
        '第三轮依据 D 第二轮的实测效果、正式部署与练习部署。C 未独立生成反馈候选。'
        '各组均复核候选、分别试训、选择续训对象，再重规划正式部署。', '',
        'A、C 两轮都只与基础库训练。B、D 第二轮与 r1 训练，第三轮分别与本组上层选择的练习部署训练。'
        '正式评估时四组都能使用继承技能 1，实际调用取决于正式部署。r2 专指 D 第二轮正式部署。', '',
        '| 组别 | 条件 | 自然开局 | 指定阵容 |', '|---|---|---:|---:|',
    ]
    for arm in COMMON:
        lines.append(f"| {arm} | {NAMES[arm]} | {rate(m, arm)} | {rate(secondary, arm)} |")
    lines += ['', '## 四项主比较', '',
              'D−A 衡量反馈选题与训练搭档共同改变的总差异。D−B 比较相同的搭档更新机制下采用反馈或预定候选的差异，'
              'B、D 的实际练习队友可随各自的第二轮结果分化。D−C 共享反馈候选，比较更新搭档与固定基础库搭档的差异。'
              '试训筛选、调用树和正式部署都可随训练条件变化，无法据此单独识别某一项 PPO 更新的贡献。'
              'D−r1 衡量超出共同起点的增量，包含额外训练。', '',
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
              '| 训练种子 | A 胜 | B 胜 | C 胜 | D 胜 | 基础库胜 | r1 胜 | D−A | D−B | D−C | D−r1 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in seeds:
        scores = m['scores'][s]
        lines.append('| ' + s + ' | ' + ' | '.join([str(scores[k]) for k in COMMON]
                     + [f"{scores['D']-scores[k]:+d}" for k in ('A', 'B', 'C', 'r1')]) + ' |')

    lines += ['', '## 重排旧技能是否改变了新技能的价值', '',
              '每轮固定新技能的网络和优先接入规则，分别在原分工与重排分工下开启或关闭新技能。'
              '重排增量是在接入新技能时重排相对原分工的胜率差。交互量再扣除关闭新技能时重排本身的增量。'
              '交互量为正表示新技能在重排后带来更大增量，仍需结合区间与整局收益判断。', '',
              '这里统计 D 上层提出的实验方案，实际终版部署可以放弃任何一项改变。'
              '同一接入规则在不同队友行为下可能产生不同的调用频率。', '',
              '| 轮次 | 原分工 | 原分工加新技能 | 只重排旧技能 | 重排后加新技能 | 重排增量及 95% 区间，百分点 | 交互量及 95% 区间，百分点 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for r in PROBES:
        p = f'probe{r}'
        change = m['stats'][f'{p}_both-{p}_add']
        interact = m['stats'][PROBE_DID[r]]
        lines.append(f"| {r} | {rate(m, f'r{r-1}')} | {rate(m, p+'_add')} | {rate(m, p+'_edit')} | "
                     f"{rate(m, p+'_both')} | {change['mean_pp']:+.2f} {interval(change)} | "
                     f"{interact['mean_pp']:+.2f} {interval(interact)} |")
    lines += ['', '对比两种接入新技能的方案。逐帧比较仅延续到首次指令不同，且要求此前指令和当前公开观察一致。'
              '旧技能分工改变指至少一个单位进入、退出或切换旧技能。指令同步改变须发生在同一帧的同一单位。', '',
              '| 轮次 | 原分工调用新技能局 | 重排后调用新技能局 | 重排后新旧同局 | 同状态旧分工变化局 | 同单位指令同步变化局 | 救回 / 丢掉 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for r in PROBES:
        v = Counter()
        for seed in seeds:
            v.update(m['usage'][seed]['probes'][str(r)])
        lines.append(f"| {r} | {v['new_in_add']} | {v['new_in_both']} | {v['new_and_old_in_both']} | "
                     f"{v['matched_role_change']} | {v['matched_both']} | {v['saved']} / {v['lost']} |")
    lines += ['', '## 从轨迹学习调用时机和对象', '',
              '在 D 上一轮正式部署上按固定规则加入本轮新技能。保留相同的 PPO 网络，只切换本轮的调用模式。'
              '对比决策树、拟合面板最佳固定模式与直接调用。这些补充检验不代表正式部署采纳了该树。'
              '树退化为常量或仅胜过直接调用时，仍不足以证明学会了按场景切换。', '',
              '| 轮次 | 对照 | 树与对照胜率差，百分点 | 95% 区间 | 动作序列改变局 | 救回 / 丢掉 |',
              '|---|---|---:|---|---:|---:|']
    mode_lines = []
    for r in PROBES:
        counts = Counter()
        modes = Counter()
        for seed in seeds:
            info = m['usage'][seed]['routing'][str(r)]
            counts.update({k: v for k, v in info.items() if k != 'first_mode'})
            modes.update(info['first_mode'])
        for k, label in [('constant', '固定模式'), ('direct', '直接调用')]:
            x = m['stats'][f'tree{r}-{k}{r}']
            lines.append(f"| {r} | {label} | {x['mean_pp']:+.2f} | {interval(x)} | "
                         f"{counts['changed_vs_'+k]} | {x['saved']} / {x['lost']} |")
        mode_lines.append(f"第 {r} 轮有 {counts['multi_mode']}/8 棵树实际用了多种模式。相对最佳固定方式，"
            f"只在一方调用的有 {counts['used_constant']} 局，双方均调用且首次时刻不同的有 {counts['when_constant']} 局。"
            f"同一时刻且此前动作和当前观测一致，首次执行者不同的有 {counts['who_constant']} 局，"
            f"执行者相同但目标提示不同的有 {counts['hint_constant']} 局。")
        detail = '、'.join(f'`{k}` {n} 局' for k, n in sorted(modes.items())) or '无记录'
        mode_lines.append(f"第 {r} 轮首次记录到的模式为{detail}，{counts['no_mode']} 局没有模式记录。")
    lines += ['', '每局只统计决策树对该轮新技能的首次选择。' + ''.join(mode_lines),
              '', '## 训练与部署的补充诊断', '',
              'B−A 和 C−A 各改变一个训练条件。第一项双差检查反馈选题的收益是否随训练搭档的更新机制变化。'
              '第二项双差使用 D 实际选择的第三轮规则，比较重排前后加入该技能的增量。'
              '若 D 放弃第三轮技能，此项可能为零。后两项双差对应上表的独立部署检验。'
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

    lines += ['', '## D 的练习部署与正式部署', '',
              '第二轮练习部署用于训练第三轮新技能。第三轮正式评估沿用第二轮正式部署作为对照。'
              '下表按优先顺序列出技能编号，重复编号表示多条规则。是否不同按完整规则比较。'
              '训练同局数按归档中技能 2、3 均有实际接管记录的局数计算，允许先后执行。预算截断单列。', '',
              '| 种子 | 第二轮正式规则 | 第三轮练习搭档规则 | 两套规则不同 | 训练同局，完整 | 训练同局，截断 | 第三轮正式规则 |',
              '|---|---|---|---|---:|---:|---|']

    def order(plan):
        return ' → '.join(q['skill'] for q in plan) or '仅基础库'

    for s in seeds:
        second, third = d['mechanisms'][s]
        formal, practice = second['plan'], second['practice_plan']
        lines.append(f"| {s} | {order(formal)} | {order(practice)} | {'是' if formal != practice else '否'} | "
                     f"{third['training_same_complete']} | {third['training_same_cut']} | {order(third['plan'])} |")
    lines += ['', '## 从反馈到实际执行', '',
              f"共有 {len(d['loop_seeds'])}/{len(seeds)} 个种子满足反馈链判据，预设要求至少两个不同种子。"
              'D 第三轮选中的可执行任务须与两项预定候选均有不同。技能 2、3 都须有实际训练更新，'
              '且在第三轮训练中和终版自然盲测中各至少同局执行一次。截断前已发生的接管计入训练接触。'
              '移除第三轮技能后，与 D 第二轮正式部署相比，至少一局在公开状态和此前指令一致时，'
              '同一单位在同一帧同时改变旧技能分工和指令。该过程判据不能单独证明胜率提升。', '',
              '两表的第三轮训练仅统计选中的试训及其续训。未选中的试训计入总预算。', '',
              '| 种子 | 选中候选 | 相对预定 a 的执行字段变化 | 相对预定 b 的执行字段变化 | 训练中技能 2 的单位步 | 技能 2 调用局 | 技能 3 调用局 | 同局出现 | 反馈链 |',
              '|---|---|---|---|---:|---:|---:|---:|---|']
    for s in seeds:
        row = d['mechanisms'][s][-1]
        fields = ['、'.join(row['changed_fields'][k]) or '无' for k in ('a', 'b')]
        lines.append(f"| {s} | {row['chosen']} | {fields[0]} | {fields[1]} | {row['retained_previous_agent_steps']} | "
                     f"{row['previous_test_active']} | {row['test_active']} | {row['both_same_game']} | "
                     f"{'是' if row['loop'] else '否'} |")
    lines += ['', '### 第三轮是否改变旧技能协作', '',
              '比较 old_only 与 r2，两边都关闭第三轮技能，保留各自对旧技能的部署。'
              '整局动作差异按指令序列哈希核对。同状态分工变化只统计双方公开观察、可用动作与此前指令'
              '仍一致时出现的技能分配差异。任一方指令首次改变后停止逐帧比较。', '',
              '| 种子 | 旧技能部署改变 | 同状态分工变化局 | 同单位指令同步变化局 | 整局动作改变局 | 救回 / 丢掉 | D 多技能并行局 |',
              '|---|---|---:|---:|---:|---:|---:|']
    for s in seeds:
        v = d['redeploy'][s]
        lines.append(f"| {s} | {'是' if v['old_plan_changed'] else '否'} | {v['matched_role_change']} | "
                     f"{v['matched_both']} | {v['changed']} | {v['saved']} / {v['lost']} | {m['usage'][s]['parallel']} |")
    lines += ['', '## 指定阵容复验', '',
              '随机生成的镜像阵容，每组 64 个开局。每个开局有八套训练结果。', '',
              '| 阵容与出生布局 | A 胜 | B 胜 | C 胜 | D 胜 | 基础库胜 | r1 胜 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for roster in ('2s3z', '3s2z'):
        for layout in ('reflect', 'surrounded'):
            name = roster + '_' + layout
            v = secondary['strata'][name]
            lines.append('| ' + name + ' | ' + ' | '.join(f"{v[a]['wins']}/{v[a]['n']}" for a in COMMON) + ' |')
    costs = d['costs'][seeds[0]]['D']
    lines += ['', '## 审计范围', '',
              f"四个训练组的每个种子均计入 {costs['steps']:,} 个原生环境步，"
              '含基础库的 450,000 步、继承开局技能的 183,336 步和两轮新增训练的 366,664 步。'
              f"每组每种子分配 {costs['dev_games']:,} 局开发评估和 14 次有效规划请求，包含每轮候选复核与试训后的续训选择。"
              '其中 3,072 局用于学习调用模式，属于额外的环境交互成本，单独计入开发预算。'
              '实际对局时长和模型输入输出长度随策略而异。经验提示与继承策略各组共享，'
              '本实验无法单独估计经验提示的贡献，结论限于这一共同起点。', '',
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
    (DIR/'V14_REPORT.md').write_text(text, encoding='utf8')
    print(text)
