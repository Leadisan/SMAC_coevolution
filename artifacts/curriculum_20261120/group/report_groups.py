"""Produce a compact Chinese report from completed native pairs and replay audits."""
import random
from statistics import mean
from native_groups import HERE,read,write

def interval(case,key, only_active=False):
    records=[r for r in case if not only_active or r['start'] is not None]
    values=([r['delta']['net'] for r in records] if key=='net' else [r['win']*100 for r in records])
    rng=random.Random(21612)
    boots=sorted(mean(rng.choices(values,k=len(values))) for _ in range(4000))
    return [round(boots[99],2),round(boots[3899],2)]

def run():
    dec=read(HERE/'decision.json')['groups']; dev=read(HERE/'replay_comparison_dev.json')
    registry=read(HERE/'development.json')
    rows=['# 神族5v5中的双人至五人技能','',
      '每个技能绑定一组存活友军、主目标、原打手及接替者。只在至少两名成员都能合法攻击同一可见敌人，且至少一名成员能在下一个八循环窗口开火时启动。技能最长五个决策步，主目标消失、两名核心之一阵亡或时间到后交回原部署。单兵层已冻结沿用原规则。','',
      '同靶让有机会的全组成员打主目标。接替让两人保持主目标，原打手仅在受威胁且武器冷却时朝降低暴露的合法方向走，队友继续攻击。牵制固定两人打主目标，第三人绑定另一个可见敌人，先尝试接触、再拉开；四五人局其余队友继续原部署。',
      '', '## 开发与独立复验','',
      '在128个已有开发开局中，满足二、三、四、五人触发条件的分别有79、109、120、127局。每档依场景顺序取24个开局，所有分支重放到同一前缀，核对双方单位、原部署订单、控制器和循环策略的记忆后分支。共360场原生开发复演。树使用决策时可见特征，每叶至少6个开发局。48个全新开局在冻结后分别试四棵树；以下每行分母都是同一组48个独立开局。','',
      '| 存活兵力 | 开发树的守卫 | 开发原→树 | 独立原→树 | 触发 / 动作实际变化 | 救回胜局 / 丢胜 | 触发局净换血差 |',
      '| --- | --- | --- | --- | --- | --- | --- |']
    labels=['主目标血盾>138才接替','副敌距第三人≤5.815牵制，否则全员同靶','副敌距第三人>1.30时两人接替，否则沿用原部署','核心中较脆弱者被至少4个可见敌人射程覆盖时牵制']
    output={}
    for k in range(2,6):
        v=dec[str(k)]; a=v['development']; h=v['validation'];cases=read(HERE/f'confirmation_{k}.json')['cases']
        rows.append(f"| {k} | {labels[k-2]} | {a['base_wins']}→{a['candidate_wins']}/24 | {h['base_wins']}→{h['candidate_wins']}/48 | {h['triggered']} / {h['changed']} | {h['gains']} / {h['losses']} | {h['local_delta_means']['net']:+.2f} |")
        output[str(k)]={'paired_bootstrap_95_win_pp':interval(cases,'win'),'conditional_local_net':interval(cases,'net',True)}
    rows+=['','净换血差按相同的最长五步计算，即对敌方造成的生命和护盾损失减去己方损失，再减去原部署的对应值。终局较早时取两支共同的观察长度。单位溅射按受伤方各单位扣血一次。局内八循环采样未捕获的恢复或中间伤害，可用逐游戏循环录像审计。当敌我数不同，第三人一边动、一边少打也是代价。','',
     '## 逐循环轨迹告诉我们的机制','',
     '- 开发D1第4局第30步。原部署u0、u3都打e2。五拍内己方分别开2次、1次，u3失75，最终负。接替让u3第30步先向西移动，u0继续输出。己方仍分别开2次、1次，e2两支均损58。副敌e1的两发从u3转给u0，u3损38，u0仍损40，最终胜。',
     '- 开发D1第6局第23步。两人打e1，第三人u4拉开。副敌e0在两支都用40个游戏循环盯着u4，已有追击关系。u4走位后，e0对u4确认开火由1次降至0次；敌人总开火3→1，我方5→4，己方损失91→56，最终负转胜。',
     '']
    for k in (3,4,5):
        r=dev[f'{k}_draw']
        rows.append(f"- {k}人开发局中，{r['audited_equal_window']}对有相同长度的录像窗口，其中{r['movements_draw']}对确实发出牵制移动。指定副敌对第三人的锁定时长高于原部署的有{r['draw_with_more_secondary_target_time']}局，确认对第三人多开火的有{r['draw_with_more_secondary_fire_on_decoy']}局。")
    rows+=['','## GLM复盘后的双人接替','']
    for ph,lbl in [('relay2dev','开发24局'),('relay2fresh','另48个独立开局')]:
        z=read(HERE/f'{ph}.json')['result']
        rows.append(f"- {lbl}中，GLM将条件收紧为接替者就绪，且冷却打手选定的移动仍在当前主目标的合法攻击距离内。原→修订为{z['base_wins']}→{z['candidate_wins']}胜，实际发出接替移动{z['relay_games']}局，触发局平均净换血差{z['local_delta_means']['net']:+.2f}。")
    admitted=[k for k,v in dec.items() if v['qualified']]
    rows+=['',('达到多重比较胜负与正向换血门槛的档位有'+','.join(admitted)+'。') if admitted else '四档均未同时取得经多重比较校正的胜负改善和正向换血。原部署保留，候选及负例保留供研究复用。','',
      '完整技能定义和守卫见 [group_policy.py](group_policy.py) 与 [guarded_relay.py](guarded_relay.py)。[开发处方与固定协议](protocol.json) · [独立准入决定](decision.json) · [逐循环角色证据](replay_comparison_dev.json) · [场景重采样不确定性](intervals.json)。']
    write(HERE/'intervals.json',output)
    (HERE/'RESULTS_ZH.md').write_text('\n'.join(rows)+'\n')
if __name__=='__main__':run()
