"""Render the two completed prospective splits from their verified result receipts."""
from prepare import HERE, read

NAMES={'parent':'原走位器','human':'最低覆盖规则','strong':'覆盖并列时保留射程','control':'普通 PPO','revised':'GLM 引导 PPO'}

def percent(x):
    return '未知' if x is None else f'{x*100:.1f}%'

def effect(x):
    if x['ci95'] is None: return '未知'
    a,b=x['ci95']
    return f"{x['diff']*100:+.1f} [{a*100:+.1f}, {b*100:+.1f}]"

def render():
    result=['# 追猎者走位与回攻的独立配对评估','']
    for split,title in [('development','开发集'),('fresh','新确认集')]:
        part=read(HERE/f'{split}_results.json'); n=part['scenes']
        result+= [f'## {title}', '', f"{n} 个独立开局，{part['games']} 局，{part['total_steps']:,} 个联合环境步。每个模型种子复用同一批开局。人工对照按预定的开发集条件选为“{NAMES[part['selected_manual']]}”。", '',
                '|执行器|整链成功 / 首次机会|实际降覆盖 / 首次机会|可判读 / 首次机会|后续可攻 / 已提交 / 重置|四步内死亡 / 首次机会|平均血盾损失|每种子胜局|', '|---|---:|---:|---:|---:|---:|---:|---|']
        for k,card in part['cards'].items():
            t=card['total']; w=t['opps']; r=card['rates']
            result.append(f"|{NAMES[k]}|{t['chain']}/{w}（{percent(r['joint'])}）|{t['actual']}/{w}（{percent(r['actual'])}）|{t['known']}/{w}|{t['return_legal']}/{t['return_submit']}/{t['return_reset']}|{t['deaths']}/{w}|{percent(r['loss'])}|{', '.join(map(str,card['wins']))} / {n}|")
        result+=['',f'训练种子顺序为 171、172、173；每个种子归一化血盾和触发数保存在 [{title}完整计数]({split}_results.json)。', '',
                 '|GLM 引导策略相对对照（差值，百分点）|整链|实际降覆盖|四步死亡|平均血盾损失|整局胜率|', '|---|---:|---:|---:|---:|---:|']
        for k in ('parent','human','strong','control'):
            e=part['pairs']['revised_minus_'+k]
            result.append('|'+NAMES[k]+'|'+ '|'.join(effect(e[m]) for m in ('joint','actual','death','loss','win'))+'|')
        result.append('')
    groups=read(HERE/'fresh_subgroups.json')
    result.extend(['## 独立集中的多方向选择', '', '每次调用的首次改善机会有至少两个改善方向时，方向网络可以接手。只有一条改善方向时，各学习策略都沿用人工规则。零改善方向的调用数另存，未进入上述分母。', '', '|策略|多方向整链 / 机会|多方向实际降覆盖|四步内存活|初始血盾 / 四步末血盾|单方向整链 / 机会|', '|---|---:|---:|---:|---:|---:|'])
    for k in groups['cards']['all']:
        m=groups['cards']['multiple_directions'][k]['pooled']; one=groups['cards']['one_direction'][k]['pooled']
        t=m['events']; q=one['events']; pct=m['per_window']
        result.append(f"|{NAMES[k]}|{t['joint']}/{t['n']}|{t['actual']}/{t['n']}|{t['alive']}/{t['n']}|{percent(pct['hp_start'])} / {percent(pct['hp_four'])}|{q['joint']}/{q['n']}|")
    h=groups['paired']['all']['revised_minus_control']; ret=groups['paired']['subsequent_ready_return']['revised_minus_control']
    result.extend(['', f"GLM 方案相对普通 PPO 的整局胜率差为 {effect(groups['glm_prediction_complete_win'])} 个百分点。所有首次机会的四步末平均血盾差为 {effect(h['hp_four'])} 个百分点，各机会按其起点减末值计算的平均损失差为 {effect(h['loss'])} 个百分点。稍后有原目标可攻窗口的机会中，四步存活差为 {effect(ret['alive'])} 个百分点；这一子集由走位后的轨迹决定。[各头种子的分组分母与结果](fresh_subgroups.json)", ''])
    behavior=read(HERE/'fresh_behavior.json')['arms']
    chosen=[case['candidate']['action'] for name,card in behavior.items() if name.startswith('revised_') for case in card['first_actual_divergences']]
    attacks=sum(a>=6 for a in chosen); stops=chosen.count(1); moves=sum(2<=a<=5 for a in chosen)
    result.extend([f"按场景、按训练种子和强规则比较，第一次实际动作不同共 {len(chosen)} 次。引导头在其中 {attacks} 次提交攻击、{stops} 次停步、{moves} 次选择另一个移动方向。训练种子 171、172、173 的整局动作完全等同于强规则的场数分别为 {', '.join(str(behavior['revised_'+str(s)]['counts'].get('equivalent_entire_game',0)) for s in (171,172,173))}。重复种子仍共享场景。[可定位的首次分岔](fresh_behavior.json)", ''])
    f=read(HERE/'fresh_results.json')
    gate=f['criteria']; verdict=lambda x:'通过' if x else '未通过'
    result.extend(['## 预设判据', '', '95% 区间按整局成对重采样、重复 20,000 次；三个训练种子固定。相对冻结的人工规则比较。', '',
                   f"- 整链差的区间下界大于 0。{verdict(gate['joint'])}。",
                   f"- 实际降覆盖差下界至少 −5 个百分点，死亡率差和血盾损失差上界各不超过 +3 个百分点。依次为{verdict(gate['actual'])}、{verdict(gate['death'])}、{verdict(gate['hp_loss'])}。",
                   f"- 整局胜率差下界分别高于原走位器和开发选定人工规则。依次为{verdict(gate['win_parent'])}、{verdict(gate['win_rule'])}。",
                   f"- 走位局部能力的综合判定{verdict(f['local_competence'])}。入库判据{verdict(f['admission'])}。", '', '## 计数口径', '',
                   '技能调用中首次出现预计能降低敌方射程覆盖的机会进入分母。实际降覆盖要求环境接受移动、同一追猎者确实位移，且下一观测可见敌人名单相同、实际覆盖数下降。未知留在分母。整链还要求在同次调用稍后出现合法回攻窗口、向绑定目标提交攻击，并观察到自身武器冷却重置。冷却重置不能证明命中特定目标。', '',
                   '血盾取启动方向决策前的归一化有效血盾，减去含当前动作在内第 4 个决策后的同一单位归一化血盾，提前终局取终局，回血的损失计 0。完整胜负保留技能未触发的对局。分组策略可能经过不同的后续局面，机会数随之变化。[预注册](protocol.json) · [逐场审计](fresh_audit.json) · [首次真实分岔](fresh_behavior.json)', ''])
    with (HERE/'REPORT.md').open('x') as stream: stream.write('\n'.join(result))

if __name__=='__main__':render()
