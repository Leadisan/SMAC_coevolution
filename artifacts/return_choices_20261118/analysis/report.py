"""Render branch measurements for each development split after native and GLM seals."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ACTIONS={'wait':'停止一拍','switch':'换攻击目标','handoff':'交回规则'}

def read(path):return json.loads(path.read_text())
def main():
    docs=['# 单次接回机会的四种处理方式','',
        '每个原生完整对局都沿用同一冻结的走位器和 P1 受伤启动条件。基线是移动后首次能攻击原目标时立即攻击。每个可比较窗口从原场景重演相同决策前缀，在该窗口采取一个替代动作，再打完整局。等待和换目标只改一次指令；交回规则覆盖当前技能调用余下时段。每次调用最多贡献一个分支位置，基线场景被多次复用。[比较口径](criteria.md) · [原生回放及实现](../native/README.md)','']
    data={}
    for split,title in [('discovery','发现用开发局'),('validation','新增开发复核局')]:
        cards=read(HERE/f'{split}_cards.json')
        raw=read(HERE/f'{split}_secondary.json')
        data[split]=cards
        total=len(cards['scenes']); n=cards['anchors']
        nr=cards['no_opportunity_scenes']
        labels='、'.join(str(x) for x in nr) or '无'
        docs+=['## '+title,'',f'{total} 个独立场景，共 {n} 次合法基线接回机会。没有机会的场景编号为 {labels}。下表的增胜和失胜按一次干预后的完整胜负判定；平局和负局同属未取胜，原始三类终局另行保留。局部血盾以同一绑定追猎者为对象，比较行动后四步或提前终局的有效血盾比例。','',
            '| 替代动作 | 可执行 / 不可执行 | 可获益的原未胜场景数 | 首步相同 / 整局动作全同 | 增胜 / 失胜 / 胜值持平（分支） | 增胜 / 失胜（不同场景） | 四步血盾改善 / 受损 ≥5 个百分点（分支） |',
            '|---|---:|---:|---:|---:|---:|---:|']
        for action,label in ACTIONS.items():
            m=cards['actions'][action]; nonwin=len(raw[action]['compatible_baseline_nonwin_scenes'])
            docs += [f"| {label} | {m['available_calls']} / {m['unavailable_calls']} | {nonwin} | {m['same_fork_action']} / {m['identical_full_actions']} | {m['terminal_call_gains']} / {m['terminal_call_losses']} / {m['terminal_call_ties']} | {len(m['win_gain_scenes'])} / {len(m['win_loss_scenes'])} | {m['local_ownerhp_gain5']} / {m['local_ownerhp_loss5']} |"]
        docs+=['',f'[按场景的全部比较]({split}_full.json) · [配对轨迹示例和条件表]({split}_cards.json) · [提前终局与双方血量]({split}_secondary.json) · [前缀及结果独立核验]({split}_verification.json)','']
        if cards['candidates']:
            li='，'.join(c['action']+' / '+c['predicate']+' / '+c['support'] for c in cards['candidates'])
            docs+=[f'在这个数据子集满足重复阈值的组合为 {li}。','']
        else:
            docs+=['18 个预设动作与条件组合中，没有组合达到跨场景重复阈值。','']
    disc,val=data['discovery'],data['validation']
    frozen=read(HERE.parent/'model/frozen.json')
    if frozen['decision']=='retain':
        docs+=['## 上层选择与解释','',
            'GLM 读完发现集的胜负、局部结果以及配对轨迹后，保留立即攻击。模型的轨迹引用通过事实核验。随后才运行新增开发场景。后者的单次干预用来定位新例外，任何在发现集未达到复现标准的条件都只作探索性报告。随后把前两批场景重新标记为发现材料，单独测试一条更具体的换目标条件。','']
    third=read(HERE/'confirmation_audit.json')
    second=read(HERE/'rediscovery.json')['conditions']
    d=third['deployed_games']; f=third['single_forks']
    docs+=['## 上层查看赢局反例后的新条件','',
          '第二次给 GLM 展示两批开发对局，其中新增场景 2 和 13 出现替代指令将基线失利改为获胜的情况。把两批开发集都视为发现材料。若已有规则此时给追猎者建议另一个合法攻击目标，采用该建议共覆盖 17 个分支，新增 2 胜、0 失、15 次胜值持平。若只有原目标合法则等待，共覆盖 72 个分支，新增 3 胜、0 失、69 次持平，全部增胜也集中在这两个场景。在场景 2 第 24 步和场景 13 第 20 步，换目标与交回规则的完整联合动作序列分别相同，不能叠加为额外两个独立增胜。GLM 选择在新的 24 个场景验证前一个更窄的换目标条件。新规则首次看到这些赢局后的解释与第一次基于 8 个场景的选择分开留档。[条件与反例明细](rediscovery.json) · [二次冻结提案](../model/followup_frozen.json)','',
          f"24 个独立确认场景中，全程立即攻击与每逢该条件便换目标均为 12 胜、12 负，逐场结果完全相同。候选策略在 {d['trigger_scenes']} 个实际对局触发 {d['trigger_calls']} 次。立即攻击基线有 {f['reference_anchors']} 个原目标接回窗口，其中 {f['matched_forks']} 次满足条件。从同一状态、循环记忆、规则记忆和动作前缀单独换一次目标，全部 {f['matched_forks']} 个分支的终局均与立即攻击相同；四步原追猎者血盾改善至少五个百分点 0 次，受损 1 次。GLM 事先要求至少两个新场景增胜且不能失胜，候选未达到入选条件。样本中未观察到的胜负差不构成普遍等效；以独立同分布开局为前提，24 个场景零胜负分歧的单侧 95% 上界仍约为 11.7%。[独立复算](confirmation_audit.json) · [整局部署核验](../followup/deployment_results.json)",'']
    docs+=['短时有利、长时持平或失利均保留。同一场景内的多个分支和相同初态反复重演不增加独立样本数。可见敌人武器覆盖数、合法动作及绑定目标是决策前特征。四步敌我血量是仅供评价的原生事后观测。']
    (HERE/'REPORT.md').write_text('\n'.join(docs)+'\n')

if __name__=='__main__': main()
