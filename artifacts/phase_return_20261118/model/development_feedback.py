"""Build compact deployment evidence directly from completed native development trajectories."""
import collections
import gzip
import json
from pathlib import Path

from freeze_improve import digest

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / 'evaluation'
MODEL = ROOT / 'model'
SEEDS = (171, 172, 173)
GATES = ('injured','old')
KINDS = ('parent','control','revised')

def read_game(split, label, scene):
    folder = EVAL / 'games' / split / label / f'scene-{scene:03}'
    completed = json.loads((folder / 'completed.json').read_text())
    attempt = folder / f"attempt-{completed['attempt']}"
    result_file = attempt / 'result.json'
    assert completed['result_sha256'] == digest(result_file)
    result = json.loads(result_file.read_text())
    trajectory = attempt / 'trajectory.jsonl.gz'
    assert result['trajectory_sha256'] == digest(trajectory)
    with gzip.open(trajectory, 'rt') as stream:
        rows = [json.loads(line) for line in stream]
    assert result['episode']['complete'] and len(rows) == result['steps']
    return rows, result['episode']['outcome']

def local_counts(rows):
    calls = collections.defaultdict(list)
    for row in rows:
        if row['owner'] is not None:
            calls[row['invocation']].append(row)
    counts = collections.Counter(invoked=len(calls))
    for window in calls.values():
        first_move = next((row for row in window if row['owner_cd'] > 8 and 2 <= row['owner_action'] <= 5 and row['native_submissions'][row['owner']] == 'accepted'), None)
        prefix = [row for row in window if first_move is None or row['step'] <= first_move['step']]
        for row in prefix:
            route = row.get('route')
            if route is None or route['has_lower_route'] is not True:
                continue
            counts['route_steps'] += 1
            counts['route_moved'] += route['move_accepted']
            counts['safer_dir'] += route['lower_move_accepted']
            counts['safer_dir_displaced'] += bool(route['lower_move_accepted'] and route['displaced'])
        if first_move is None:
            assert not any(row['phase_eligible'] for row in window)
            continue
        counts['moved'] += 1
        eligible = [r for r in window if r['phase_eligible']]
        if not eligible:
            continue
        counts['opportunity'] += 1
        first = eligible[0]
        counts['first_attack'] += first['owner_action'] == 6 + first['target']
        counts['return'] += any(r['bound_attack_reset'] and r['native_submissions'][r['owner']] == 'accepted' for r in eligible)
    return counts

def evidence(split, scenes):
    rule = {}
    cards = {}
    scene_games = {}
    for scene in range(1,scenes+1):
        _,rule[scene] = read_game(split, 'rule', scene)
    for gate in GATES:
        for kind in KINDS:
            runs = []
            for seed in ((172,) if kind=='parent' else SEEDS):
                name = f'{gate}_{kind}_{seed}'
                counts = collections.Counter()
                for s in range(1, scenes+1):
                    rows, outcome = read_game(split, name, s)
                    counts.update(local_counts(rows))
                    counts['wins'] += outcome == 'win'
                    scene_games[name,s] = (rows,outcome)
                runs.append(counts)
            totals = sum(runs,collections.Counter())
            fields = ('invoked','moved','opportunity','first_attack','return','route_steps','route_moved','safer_dir','safer_dir_displaced')
            cards[f'{gate}_{kind}'] = dict(wins=[c['wins'] for c in runs], **{field:totals[field] for field in fields})
    examples = []
    for s in range(1,scenes+1):
        parent, old_outcome = scene_games['injured_parent_172',s]
        for seed in SEEDS:
            revised, new_outcome = scene_games[f'injured_revised_{seed}',s]
            for old,new in zip(parent,revised):
                assert old['before_sha256'] == new['before_sha256'] and old['masks']==new['masks']
                if old['actions']==new['actions']:
                    continue
                assert old['phase_eligible'] and new['phase_eligible'] and new['phase_used']
                assert old['parent_hidden_after_sha256'] == new['parent_hidden_after_sha256']
                owner, target = old['owner'], old['target']
                prior = [r for r in parent if r['invocation']==old['invocation'] and r['step']<old['step'] and r['route'] and r['route']['move_accepted']]
                assert prior
                first = prior[0]
                examples.append(dict(scene=s,seed=seed,invocation=old['invocation'],owner=owner,target=target,
                                     move_step=first['step'],move=first['owner_action'],lower_routes=first['route']['lower_moves'],
                                     move_displaced=first['route']['displaced'], step=old['step'], cd=round(old['owner_cd'],2),
                                     old_action=old['owner_action'],new_action=new['owner_action'],
                                     bound=6+target,old_reset=old['cooldown_reset'],new_reset=new['cooldown_reset'],
                                     old_outcome=old_outcome,new_outcome=new_outcome))
                break
    return dict(split=split, scenes=scenes, rule_wins=sum(x=='win' for x in rule.values()), cards=cards, paired_first_divergences=examples)

def create_prompt():
    data = evidence('development', 8)
    folder = MODEL / 'deploy'
    (folder / 'evidence.json').write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    lines = ['DEPLOY。请为星际争霸 II 追猎者选上层启动时机。P1 injured只在有效血盾≤80%时允许启动；P0 old取消受伤条件。每种库分别选old或injured。首要比较仍是各库同时固定在P1。父库只有冻结的v8/172一个走位器；control与revised共享它，仅在冷却期已移动且原目标重新可攻时分别由普通PPO头、额外CE权重0.05的头选动作，各有171、172、173三个种子。不要只看条件分数，结合整局胜负、移动与实际接回，并保留证据不足的解释。不同轨迹的总移动机会会不同；相同状态第一次移动前各组都被锁定原策略。',
             '以下全为本轮8个开发场景。字段依次为：胜局列表（每项/8），技能调用数，曾冷却移动调用数，随后原目标可攻调用数，首次机会选原目标攻击的调用数，曾提交原目标攻击且观察到自身冷却重置的调用数，同一调用首次移动前及该步有严格降暴露路线的决策数/其中接受移动/其中选严格改善方向/其中实际位移。重置不能证明命中。开发纯规则胜局='+str(data['rule_wins'])+'/8。']
    for name,c in data['cards'].items():
        lines.append(name+' '+str(c['wins'])+' '+','.join(str(c[k]) for k in ('invoked','moved','opportunity','first_attack','return'))+' '+ '/'.join(str(c[k]) for k in ('route_steps','route_moved','safer_dir','safer_dir_displaced')))
    independent = json.loads((EVAL / 'development_cards.json').read_text())
    assert independent['rule_wins'] == data['rule_wins']
    for name, caps in data['cards'].items():
        check = independent['arms'][name]
        assert caps['opportunity'] == check['eligible_windows'] and caps['return'] == check['accepted_successful_windows']
    shadow = json.loads((ROOT/'analysis/development_shadow.json').read_text())['totals']['first']
    lines.append('冻结父策略原轨迹逐步原生重放，各头看到了完全相同的可攻掩码和循环记忆。固定每次调用的首个可攻状态，各策略会选择原目标的计数（eligible为共同分母；本项不预测实际重置或后续胜负）：'+json.dumps(shadow,separators=(',',':')))
    witness = json.loads((ROOT/'routes/baseline_development.json').read_text())['examples']['injured_parent_172']['first_stop']
    move, attack = witness['cold_move'], witness['eligible']
    lines.append(f"原版轨迹 {witness['scene']} 调用{witness['inv']}：u{witness['owner']}在第{move['step']}步发出冷却移动，实际位移{move['route']['displacement']:.2f}；第{attack['step']}步原目标e{witness['target']}可攻、冷却{attack['owner_cd']:.2f}，选停止，下一观测冷却{attack['owner_cd_after']:.2f}。说明停止也可能伴随重置。")
    examples = data['paired_first_divergences']
    if examples:
        candidate = next((x for x in examples if x['old_outcome'] != x['new_outcome']),examples[0])
        lines.append('同前缀首次动作分岔例（动作1停止，2–5移动，6+目标编号攻击）；终局差异不可单归因此步：'+json.dumps(candidate,separators=(',',':'),ensure_ascii=False))
    else:
        lines.append('本开发集P1修复头与父库未出现同前缀动作分岔。')
    lines.append('仅回复JSON：{"parent":"injured或old","control":"injured或old","revised":"injured或old","witness":{"rule_wins":整数,"revised_injured_opportunity":整数,"revised_injured_return":整数},"reason":"短句，说明依据及同分处理","uncertainty":"短句"}。相等胜局请准确写持平，允许维持原调度。')
    (folder/'prompt.txt').write_text('\n'.join(lines)+'\n')

if __name__ == '__main__':
    create_prompt()
