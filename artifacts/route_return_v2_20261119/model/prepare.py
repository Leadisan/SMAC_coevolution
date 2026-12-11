"""Pack only verified development branches for one coding-client review."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / 'evidence'
anchors = json.loads((EVIDENCE / 'anchors.json').read_text())
lines = []
for index, anchor in enumerate(anchors):
    branches = []
    signatures = set()
    for action in [1, *anchor['directions']]:
        path = EVIDENCE / 'games' / f'{index:02d}' / f'action-{action}' / 'result.json'
        record = json.loads(path.read_text())
        assert record['case'] == anchor and record['other_four_unchanged'] and record['verified_prefix'] == anchor['step'] - 1
        assert record['episode']['complete'] and record['policy_after'] == 'injured_human_172'
        info, stats = record['anchor'], record['stats']
        signatures.add((info['before_sha256'], info['hidden'], info['manager']))
        observed = stats['observed'] if stats['observed'] is not None else '?'
        attack = stats['bound_reset_steps'][0] if stats['bound_reset_steps'] else '-'
        health = round(100 * stats['fixed_window_hp'][-1]['ratio'], 1)
        result = 'W' if stats['outcome'] == 'win' else 'L'
        branches.append(f'{action}/{observed}/{attack}/{health:g}/{result}')
    assert len(signatures) == 1
    lines.append(f"D{anchor['scene']}t{anchor['step']} u{info['owner']}>e{info['target']} start{stats['start']} " + ' '.join(branches))
assert len(lines) == 11
prompt = '''请为本项目的星际争霸II游戏走位PPO训练代码审阅一项奖励改动。你是本轮上层。以下全部为开发数据，11个时刻来自5个开局，共37条真实对照轨迹。每行同开局、同前缀、同角色/目标、同控制器记忆，只换追猎者一个原生动作，随后双方使用相同代码。1=停止，2..5为合法移动。每项为 动作/下一观测覆盖敌人数/随后明确攻击原目标并冷却重置的步号(无为-)/固定四拍末剩余血盾百分比/整局胜负。?表示不可比。覆盖少代表暂时更少敌人能打它。W/L并不等于该动作的预期胜率。\n''' + '\n'.join(lines) + '''\n开发对照中存在既能降覆盖又能回攻的分支，也同时存在回攻代价、无差异与死亡。模型输出的预测只用未来新开局验证。固定P1受伤门槛、原目标、4拍及回攻规则；双方同一冻结v8、同样的当前可见输入/合法动作，相同的强人工规则先验(最低预计覆盖并列优先仍在原目标攻击距离)，仅在首次冷却移动前存在至少2个严格改善方向时训练动作头。两组均PPO，各3种子×4096环境步。人类提供可实施的附加回报 w*(J-lambda*L)：J=本次调用首次受训决策接受了移动且同名单实测覆盖下降，并在同调用内随后提交原目标攻击且观察到冷却重置、调用末存活；L=至调用末血盾比例损失，死亡=1。J、L只进训练目标。普通组w=0。你可选择小预算受控试训或保留规则；焦点joint_return的lambda=0.5，survival_first的lambda=1，权重可选0.05、0.10、0.20。回答紧凑JSON：decision(train|retain), focus(joint_return|survival_first), joint_weight(上述之一), witness:{scene:3,step:26,return_action:?,no_return_action:?,return_action_won:true或false}, counterexample(另一行的真实例及为何不能只追求回攻), requirement(一条可执行训练需求), prediction(能被独立整局和局部结果推翻的方向预测), falsifier。只要JSON。'''
(HERE / 'improve' / 'prompt.txt').write_text(prompt + '\n')
