"""Connect frozen upper proposals to full-game outcomes on independent scenes."""
import numpy as np
from prepare import HERE,STUDY,PLANS,KINDS,SEEDS,arm_for,read,write

def showpct(x):
    return f'{100*x:.1f}%'
def fmt(x):
    return f"{x['estimate']*100:+.1f} [{x['ci95'][0]*100:+.1f}, {x['ci95'][1]*100:+.1f}]"
def frac(x,y):
    return f'{x}/{y}'
def main():
    frozen=read(STUDY/'model/deploy/frozen.json')
    fresh=read(HERE/'fresh_cards.json')
    paired=read(HERE/'fresh_paired.json')
    audit=read(HERE/'fresh_audit.json')
    n=fresh['scenarios']
    wins={(r['arm'],r['scene']):r['win'] for r in audit['scene_arms']}
    p={'P1':'injured','P0':'old'}
    old,new=(p[frozen[k+'_plan']] for k in ('old','new'))
    draws=np.random.default_rng(11091).integers(0,n,size=(20000,n))
    def contrast(a,ka,b,kb):
        x=np.asarray([[int(wins[arm_for(a,ka,s),i])-int(wins[arm_for(b,kb,s),i]) for s in SEEDS] for i in range(1,n+1)])
        v=x.mean(axis=1)
        return dict(estimate=float(v.mean()),ci95=np.quantile(v[draws].mean(axis=1),[.025,.975]).tolist(),
                    gains=[int((x[:,i]>0).sum()) for i in range(3)],losses=[int((x[:,i]<0).sum()) for i in range(3)])
    table={}
    for kind in ('parent','revised'):
        table[kind+'_old_description']=fresh['arms'][old+'_'+kind]['wins']
        table[kind+'_new_description']=fresh['arms'][new+'_'+kind]['wins']
    within={k:contrast(new,k,old,k) for k in ('parent','revised')}
    upper=dict(old_plan=frozen['old_plan'],new_plan=frozen['new_plan'],plan_changed=old!=new,
        four_cells=table,within_library_new_minus_old_description=within,chosen_full_policy_minus_parent=contrast(new,'revised',old,'parent'),
        P1_minus_P0_library_interaction=paired['P1_minus_P0_interaction_revised_minus_parent'],
        conclusion_scope='Frozen one-call plan selections. Selecting same plan produces identical policy within library; no plan-choice benefit is estimable in that case. No upper weight updates.')
    write(HERE/'upper_results.json',upper)
    labels={'parent':'原走位与立即接回','human':'人工选最低预计暴露','control':'普通 PPO','revised':'GLM 反馈引导 PPO'}
    lines=['# 走位改进的原生复测','',
        f"完整开发评估 136 局，独立复测 {fresh['games']} 局，对应 24 个独立场景。每个场景执行一次全队规则、两种上层计划下各八套底层策略。规则基线独立胜局为 {fresh['rule_wins']}/24。三种头训练种子共享一份冻结走位器。局部统计为首次出现改善方向的调用，未知端点保留在机会分母，整局胜负配对按同一开局进行。[协议](protocol.json) · [回放审计](seal_audit.json)",'',
        '| 上层 | 执行器 | 实际胜局（每种子/24） | 选预测较好方向 / 机会 | 确认位移且暴露下降 / 机会 | 暴露比较未知 / 机会 | 实际降低且接回 / 机会 | 攻击原目标且重置 / 冷却移动后可攻击 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for gate,plan in [('P1','injured'),('P0','old')]:
        for k in ('parent','human','control','revised'):
            a=fresh['arms'][plan+'_'+k];c=a['all'];den=c['route_windows']
            values=[gate,labels[k],'、'.join(map(str,a['wins'])),frac(c['route_first_chosen_lower'],den),
                    frac(c['route_actual_move_lower'],den),frac(c['route_unknown_actual'],den),
                    frac(c['route_actual_and_return'],den),frac(c['return_accepted_bound_reset_calls'],c['return_eligible_calls'])]
            lines.append('| '+' | '.join(values)+' |')
    lines+=['','## 主要比较','','P1 针对血盾不超过 80% 的追猎者。表内为平均三个固定种子的差值，单位为百分点。区间按同一批独立场景成组重采样 20,000 次。无分歧时的零宽经验区间只描述被抽到的场景。','',
            '| 引导策略相对 | 逐种子增胜 / 失胜 | 胜率差 [95% 区间] | 选预测较好方向差 [95% 区间] | 位移且实际降低差 [95% 区间] | 四步血盾变化差 [95% 区间] |',
            '|---|---|---:|---:|---:|---:|']
    for k in ('parent','human','control'):
        v=paired['injured_revised_minus_'+k]
        rates=v['rates'];diff='、'.join(frac(a,b) for a,b in v['gained_lost'])
        lines.append('| '+' | '.join([labels[k],diff,fmt(v['win']),fmt(rates['chosen_lower_on_first_opportunity']),
                     fmt(rates['confirmed_move_and_lower_on_first_opportunity']),fmt(rates['t4_health_difference_from_start'])])+' |')
    lines+=['','动作前使用同一批队伍可见敌人的一决策步武器覆盖几何预测；实测下降要求同单位有被接受的移动、下步有位置变化、相同敌人标签集合下的武器覆盖数变少。死亡或可见集合改变时，无法评价其暴露差。接回要求原绑定目标攻击命令被接受且随后观察到自身冷却重置，无法由此确认指定对象受到伤害。[全量局部计数](fresh_cards.json) · [配对区间](fresh_paired.json)','',
            '## 能力反馈与上层门槛','',
            f"旧能力描述选择 {frozen['old_plan']}，更新后能力描述选择 {frozen['new_plan']}。对同一新版底层，两次描述所选计划的逐种子胜局分别为 {table['revised_old_description']} 和 {table['revised_new_description']}；胜率差为 {fmt(within['revised'])} 个百分点。固定 P1/P0 再比较两库上的计划差，交互为 {fmt(upper['P1_minus_P0_library_interaction'])} 个百分点。上层选择只来自开发局能力卡，每局运行使用冻结计划。[交叉复测](upper_results.json) · [冻结回复](../model/deploy/frozen.json)",'']
    (HERE/'REPORT.md').write_text('\n'.join(lines))
if __name__=='__main__':main()
