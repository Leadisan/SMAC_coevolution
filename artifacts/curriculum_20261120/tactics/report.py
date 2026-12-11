"""Render the measured Protoss 5v5 skill test for the study report."""
from pathlib import Path
from run_games import HERE,read

R=HERE/'reports'
F=HERE/'confirmation_300/reports'
L=HERE/'bait_64/reports'
def load(d,name):return read(d/(name+'.json'))

def score(s):
    return (f"{s['baseline']['win']} → {s['candidate']['win']}",f"{s['gained']} / {s['lost']}",
            f"{s['old']['stable']} → {s['new']['stable']}",f"{s['old']['deaths']} → {s['new']['deaths']}")

def line(name,report):
    return '| '+' | '.join((name,f"{report['n']}",*score(report)))+' |'

def ci(r):return ' 至 '.join(f'{100*x:+.1f}' for x in r['win_delta_paired_ci95'])

def main():
    form=load(F,'F300_300_form_only')
    formal_bait=load(F,'F300_300_tracked_bait_observed')
    panel=load(F,'panel_holm')['results']
    formal_match=load(F,'F300_300_tracked_bait_matched_pursuit')
    formal_created=load(F,'F300_300_tracked_bait_created')
    lure=load(L,'L64_64_tracked_bait_observed')
    match=load(L,'L64_64_tracked_bait_matched_pursuit')
    new=load(L,'L64_64_tracked_bait_created')
    hull=load(F,'F300_300_form_only_created')
    dev_match=load(R,'D2_32_tracked_bait_matched_pursuit')
    raw=load(L,'L64_64_tracked_bait_raw_exchange')
    pilot=load(R,'fresh_64_form_only')
    mc=lure['new']['mechanism_games']
    def admitted(r):
        return r['net']>0 and r['mcnemar_two_sided']<.05
    form_status='达到正式配对胜率门槛' if panel['form_only']['admits_win_evidence'] else '未达到正式配对胜率门槛，保留原部署'
    lure_status='在正式共同面板上通过三项 Holm 校正，且已复现角色交接' if panel['tracked_bait']['admits_win_evidence'] and formal_match['counts']['new']['complete'] else '正式胜率未通过三项 Holm 校正，保留为行为候选'
    content=[
        '# 神族 5v5 的局部少敌、诱饵接应和列阵实验','',
        f"**开局列阵后接敌**在全新 300 对中的原部署与候选分别为 {form['baseline']['win']}/300、{form['candidate']['win']}/300，{form_status}。配对差为 {100*form['win_delta']:+.1f} 个百分点，95% 场景自助区间为 {ci(form)}，双侧精确 McNemar p = {form['mcnemar_two_sided']:.4g}。此前另 64 对为 {pilot['baseline']['win']} 胜与 {pilot['candidate']['win']} 胜，作为独立的小规模复核单列。",
        '',
        f"**单兵回引、双人接应**在正式 300 对中为 {formal_bait['baseline']['win']}/300 与 {formal_bait['candidate']['win']}/300，{lure_status}。配对差 {100*formal_bait['win_delta']:+.1f} 个百分点，95% 区间 {ci(formal_bait)}，双侧 p = {formal_bait['mcnemar_two_sided']:.4g}，Holm 校正 p = {panel['tracked_bait']['p_holm']:.4g}。独立小样本为 {lure['baseline']['win']}/64 与 {lure['candidate']['win']}/64。",
        '',
        '## 胜负、局部机会和伤亡','',
        '| 策略及场景 | 对数 | 胜局  原→新 | 翻赢 / 翻输 | 三拍局部优势局数  原→新 | 我方累计阵亡  原→新 |',
        '|---|---:|---:|---:|---:|---:|']
    for a,title in [('isolate','单步减少威胁来源'),('strict_isolate','预期降至一到两名才动'),('bait_observed','单兵回引，其他队友接应'),('verified_bait_observed','须已有一名接应者可攻'),('hold','原地等待，接敌或到期释放'),('glm_gather','GLM 的四格聚合等待'),('form_wait','列阵后等待'),('form_only','只列阵，随即恢复原部署')]:
        content.append(line('D1 '+title,load(R,'D1_24_'+a)))
    content.extend([line('D2 只列阵',load(R,'D2_32_form_only')),line('D2 追击线索和两名固定接应者',load(R,'D2_32_tracked_bait_observed')),
        line('新开局 只列阵，小规模复核',pilot),line('新开局 只列阵，正式确认',form),
        line('另一批新开局 固定诱饵和双接应',lure),line('正式300对 固定诱饵和双接应',formal_bait),'',
        '三拍局部优势沿用原始口径。在首个永久阵亡之前，同一个可见敌人在连续三个决策起点可以威胁我方；全队可还击的不同敌方来源只有一到两个；处于原生射程且攻击指令合法的友方人数严格大于敌方来源数，且至少为两人。此口径不要求我方武器已经冷却。胜率分母包含所有局，包括技能未触发的局。','',
        '## 追击、接应和局部少敌如何区分','',
        f"在正式 300 对里，{formal_bait['new']['mechanism_games'].get('attempt',0)} 局启动回引，{formal_bait['new']['mechanism_games'].get('enemy_order_and_both_converged',0)} 局确认追兵与诱饵同向移动，{formal_bait['new']['mechanism_games'].get('handoff',0)} 局进入交接，{formal_bait['new']['mechanism_games'].get('at_least_two_cover_fire',0)} 局两人实射，{formal_bait['new']['mechanism_games'].get('pursuit_then_two_cover_fire',0)} 局按候选合同完整串联。以相同角色、地点、窗口和更严格的追敌绑定回测，原部署 {formal_match['counts']['old']['complete']} 局、候选 {formal_match['counts']['new']['complete']} 局；仅候选有完整行为 {len(formal_match['complete_gained_seeds'])} 局，仅原部署有 {len(formal_match['complete_lost_seeds'])} 局。同一分岔后出现三拍同靶局部少敌的计数仅候选 {len(formal_created['same_target_only_candidate'])}、仅原部署 {len(formal_created['same_target_only_control'])}。", '',
        '正式回放给出了相反的胜负实例。种子 143890057 的第 15 拍 u4 回引 e0，第 16 拍 u0、u1 接应，原部署负、候选胜。种子 143890027 的第 10 拍 u1 回引 e4，第 13 拍 u2、u3 接应成功，原部署胜、候选负。两例都只在候选侧完成严格序列。', '',
        f"在独立 64 局候选中，{mc.get('attempt',0)} 局启动、{mc.get('move_realized',0)} 局实际移动，{mc.get('enemy_order_and_both_converged',0)} 局看到被绑定的敌人锁定诱饵且双方同拍向接应区移动。{mc.get('handoff',0)} 局进入两人均能接手的阶段，{mc.get('at_least_two_cover_fire',0)} 局两人随后均对指定敌人下攻击令并实际重置冷却。要求这些事件在一次绑定内按顺序全部出现，共 {mc.get('pursuit_then_two_cover_fire',0)} 局。",
        '',
        f"把该局绑定的诱饵、敌人、接应者、地点和时限同时套回配对原部署；要求敌方锁定同一诱饵持续覆盖位移拍两端，再由两名接应者开火。符合完整序列的原部署 {match['counts']['old']['complete']} 局、候选 {match['counts']['new']['complete']} 局，独有序列数量为原部署 {len(match['complete_lost_seeds'])}、候选 {len(match['complete_gained_seeds'])}。开发例 120200000 第 5–6 拍 e1 追随 u1，第 7 拍 u0、u3 均能接应且随后都出手；原部署同期只有 u3 出手，两局均胜。反例 120100002 第 10 拍 e1 与 u3 都向接应区移动，但玩家 2 回放显示 e1 锁定的是 u1。",
        '',
        f"在发生第一次不同动作后，检查随后 1–4 拍内开始的持续三拍窗口，同时排除分岔时已经满足的目标。独立回引样本中同一目标仅候选出现 {len(new['same_target_only_candidate'])} 局，仅原部署出现 {len(new['same_target_only_control'])} 局。正式列阵样本中任一目标的相应计数为 {len(hull['same_target_only_candidate'])} 与 {len(hull['same_target_only_control'])}。稀有的完整追击序列和创造局部人数优势可分别成立。",'',
        '## 回引过程中付出了多少','',
        f"仅对发生实际分岔的 {raw['divergent']} 对回引轨迹，从首次分支逐游戏循环读两方的血盾下降和武器冷却重置。下表为这些局的累计量；群攻同时伤到多个单位时，每一份受损只计一次。",'',
        '| 离首次不同动作的时间 | 我方失去血盾  原→新 | 敌方失去血盾  原→新 | 我方出手  原→新 | 敌方出手  原→新 | 诱饵失去血盾  原→新 | 绑定敌人失去血盾  原→新 |',
        '|---|---:|---:|---:|---:|---:|---:|'])
    for w,title in [('first4','前四拍'),('next4','随后四拍')]:
        bundle=raw['summary'][w]
        def fmt(m,k):
            z=bundle[m][k]
            return f"{z['old']:.1f} → {z['new']:.1f}"
        content.append('| '+' | '.join((title,fmt('hp_shield_damage','own'),fmt('hp_shield_damage','foe'),fmt('actual_cooldown_resets','own'),fmt('actual_cooldown_resets','foe'),fmt('hp_shield_damage','bait'),fmt('hp_shield_damage','bound_foe')))+' |')
    content.extend(['','## 可复演的游戏技能合同','',
        '| 技能 | 对象与启动条件 | 每拍动作与结束条件 | 核验 |','|---|---|---|---|',
        '| 主动减少来源 | 绑定一名友方和可见共同目标；友方没有要保留的就绪射击 | 选择一个合法方向；严格版要求一步预测可还击来源剩 1–2 且同靶支援人数更多；最多三个调用步 | 检查原生位移、下一拍来源及同靶三拍窗口，最后核对整局 |',
        '| 固定诱饵与双接应 | 绑定非巨像诱饵、可见敌人和两名接应者；用两次可见位置、首次视野中的最近队友判断可能追谁；一名接应者已在射程内，另一名处于预测可接应位置 | 诱饵最多回移三拍；一名可攻的接应者可继续攻击。两名均可攻后，锁同一目标最多三拍；目标丢失、角色死亡、到期或已完成即交还 | 玩家 2 原始回放识别实际敌方订单，实际移动、两名队友真实出手和配对整局分别统计 |',
        '| 只列阵 | 在开局利用己方位置及公共搜索点排布；狂热者靠前，远程分开 | 在可用的四向移动中接近各自位置，最多五拍。敌方已经威胁我方、两名队员可以同攻、队形就绪或预算结束，立即交回冻结原部署 | 检查实际移动、释放原因、整局胜率与伤亡 |',
        '| 对照等待 | 与上述使用相同的公开接敌/受威胁释放条件 | 最多前十拍。分别执行从初始位置静止、先列阵再静候、GLM 的最近友军大于四格才聚合 | 逐局使用同一初始种子、相同基础指挥和合法动作掩码 |','',
        '部署只使用公开轨迹。玩家 2 的目标订单、发动攻击和被隐藏单位数据仅用于事后评价。正式样本独立于开发和 64 对列阵复核；完成回执、种子、开局状态、动作分岔前缀、轨迹及 SC2Replay 哈希均逐对核验。','',
        '[共同面板校正后的胜率](confirmation_300/reports/panel_holm.json) · [正式回引结果](confirmation_300/reports/F300_300_tracked_bait_observed.json) · [正式列阵结果](confirmation_300/reports/F300_300_form_only.json) · [独立回引结果](bait_64/reports/L64_64_tracked_bait_observed.json) · [两臂同条件追击核验](bait_64/reports/L64_64_tracked_bait_matched_pursuit.json) · [逐循环换血](bait_64/reports/L64_64_tracked_bait_raw_exchange.json) · [主动减少来源的配对诊断](reports/D1_24_strict_isolate_created.json)'])
    (HERE/'战术训练与复验.md').write_text('\n'.join(content)+'\n')


if __name__=='__main__':main()
