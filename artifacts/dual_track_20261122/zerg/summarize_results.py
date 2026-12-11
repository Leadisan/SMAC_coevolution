"""Read-only comparisons of the prespecified four arms and the locked 300-pair deployment."""
import json,gzip,random,statistics,math
from collections import Counter
from pathlib import Path
from audit_dual import HERE,read,save
def q(v,p):
    return sorted(v)[round(p*(len(v)-1))]
def resample(vals):
    rng=random.Random(8317)
    bs=[sum(rng.choices(vals,k=len(vals)))/len(vals) for _ in range(12000)]
    return [round(100*q(bs,p),2) for p in (.025,.975)]
def difference(a,b):
    assert len(a)==len(b)
    a=[int(x['new']=='win') for x in a]
    b=[int(x['new']=='win') for x in b]
    ds=[hi-lo for lo,hi in zip(a,b)]
    return dict(gain=ds.count(1),drop=ds.count(-1),mean_pp=round(100*sum(ds)/len(ds),2),paired_bootstrap_pp=resample(ds))
def factorial():
    d=read(HERE/'audit_test.json'); arms=read(HERE/'release.json')
    b,s,t,c=[d[arms[k]]['cases'] for k in ('base','new','tree','both')]
    assert all(x['seed']==y['seed']==z['seed']==v['seed'] for x,y,z,v in zip(b,s,t,c))
    effects=[int(c0['new']=='win')-int(s0['new']=='win')-int(t0['new']=='win')+int(b0['new']=='win') for b0,s0,t0,c0 in zip(b,s,t,c)]
    return {'new_on_base':difference(b,s),'new_on_tree':difference(t,c),'tree_on_base':difference(b,t),'tree_on_new':difference(s,c),'interaction_pp':round(100*sum(effects)/len(effects),2),'interaction_paired_bootstrap_pp':resample(effects)}
def initial_pulse_health(split):
    d=read(HERE/f'audit_{split}.json')
    result={}
    for arm,rep in d.items():
        if arm=='forecast':continue
        groups={}
        for i,case in enumerate(rep['cases']):
            detail=case['first']
            if not detail:continue
            who=detail['roles']
            step=detail['step'];key=who['skill'];affected=who['actor'];partner=who['partner']
            row=groups.setdefault(key,dict(cases=0,up=0,down=0,matched_short_window=0,front_d4_delta=[],partner_d4_delta=[],ally_d4_delta=[],short_example=[]))
            row['cases']+=1
            row['up']+=case['old']!='win' and case['new']=='win'
            row['down']+=case['old']=='win' and case['new']!='win'
            tr=[]
            for sub in ('forecast',arm):
                f=HERE/'games'/split/sub/f'{i:03d}'/'trace.gz'
                with gzip.open(f,'rt') as z:tr.append(json.load(z))
            if any(len(trace)<=step+4 for trace in tr):continue
            aft=[trace[step+4][1] for trace in tr]
            def blood(team,member):return team.get(member,[None,None,0])[2]
            row['matched_short_window']+=1
            def delta(member):return round(blood(aft[1],member)-blood(aft[0],member),3)
            row['front_d4_delta'].append(delta(affected))
            if partner:row['partner_d4_delta'].append(delta(partner))
            row['ally_d4_delta'].append(round(sum(x[2] for x in aft[1].values())-sum(x[2] for x in aft[0].values()),3))
            if case['old']!=case['new'] and len(row['short_example'])<4:
                row['short_example'].append(dict(seed=case['seed'],step=step,role=who,old=case['old'],new=case['new'],hp4_actor=[blood(z,affected) for z in aft],hp4_partner=[blood(z,partner) for z in aft] if partner else None))
        for key,row in groups.items():
            for k in ['front_d4_delta','partner_d4_delta','ally_d4_delta']:
                row[k]=round(statistics.mean(row[k]),3) if row[k] else None
        result[arm]=groups
    return result
def table_row(label,a):
    s=a['total']; groups=' / '.join(str(c['wins']) for c in a['thirds'])
    return f"| {label} | {s['wins']}/{s['games']} | {groups} | {s['actual_changed']} | {s['gained']} / {s['lost']} |"
def write():
    f=factorial(); c=read(HERE/'audit_confirmation.json');t=read(HERE/'audit_test.json'); d=read(HERE/'audit_develop.json')
    base=c['forecast'];arm=c['refined_both']; a=arm['total']; bu=base['total']; shift=difference(base['cases'],arm['cases'])
    inspection={k:initial_pulse_health(k) for k in ['develop','test','confirmation']}
    save(HERE/'skill_effects.json',dict(factorial=f,confirmation=shift,first_divergence_bound_roles_4step_hp=inspection))
    rows=[table_row(k,t[n]) for n,k in [('forecast','原部署'),('refined','双人接敌'),('guardtree','技能树'),('refined_both','组合')]]
    lines=['# 虫族 5v5 双线训练与原生整局复测','',
    f"在预先冻结的 300 个新开局上，四拍推演原部署赢 {bu['wins']} 局，双线组合赢 {a['wins']} 局（{100*a['wins']/300:.1f}%）。组合实际改变 {a['actual_changed']} 局，挽回 {a['gained']} 局、丢掉 {a['lost']} 局。配对胜率差为 {shift['mean_pp']:+.2f} 个百分点，按整局重抽的 95% 区间为 {shift['paired_bootstrap_pp']}。",'',
    '## 新技能与树如何得到','',
    '开发轨迹中，首名队友阵亡前有可见威胁的局面，最后输掉的开局平均只有 0.72 名其余队友可打同一威胁，赢局为 1.30。针对这一现象试验双人同步接敌。全员存活、前方队员准备接近可见目标、队友还够不到它时，绑定前方队员、后方刺蛇和同一敌人。前者可暂缓推进，刺蛇靠近共同射程。任一方已就绪的射击优先。援兵进入射程、角色或目标失效、或两拍到期就交回原部署。','',
    '第一版在 24 个配对开发局中将 20 胜降至 18 胜。一次把仅剩 42.44 血的援兵调离原路线，四拍后援兵阵亡，原部署还有 30.99 血。修订后保留双方已有的明确攻击命令，还要求援兵至少有 80% 生命且上一拍没有掉血。复演为 19/24，仍保留为候选。','',
    '旧库线使用 52 个原生训练开局的 152 个相同前缀、911 个完整替代续局。每种方案均从原始种子建局。对短时锁靶、单兵换血、双兵同靶、分侧接敌、掩护撤离和阻挡追兵六类技能拟合深度三的树，每个样本绑定具体队员和敌人，主要标签为相对原分支的整局胜负，少量参考八拍净换血。每片叶用按开局等权的收益给不同技能和持续时长打分，保存单拍、观察到开火交回、四拍这三种锁靶选项。各技能先用自己的绑定规则选出执行者、搭档和敌人，树在候选组间比较。','',
    '初版树在 24 个开发开局为 14 胜、原部署为 20 胜。按每局第一个真正改令的机会训练深度二许可树，保留执行者生命不高于 84.11 且已到第 12 拍的机会。修订树为 21/24，仅 4 局改令。逐局留一重新拟合时净丢 4 胜，调用条件的估计仍不稳。修订后组合在同批开局为 20/24。','',
    '## 冻结后的四组复测','',
    '| 部署 | 胜局 | 三组各 8 局的胜数 | 实际改令开局 | 挽回 / 丢胜 |','|---|---:|---|---:|---|',*rows,'',
    f"固定旧库和新技能时，增加决策树的胜率差分别为 {f['tree_on_base']['mean_pp']:+.2f} 和 {f['tree_on_new']['mean_pp']:+.2f} 个百分点。交互差 {f['interaction_pp']:+.2f} 个百分点，配对 95% 区间 {f['interaction_paired_bootstrap_pp']}。",'',
    '## 全新 300 对复测','',
    '| 部署 | 胜局 | 三组各 100 局的胜数 | 实际改令开局 | 挽回 / 丢胜 |','|---|---:|---|---:|---|',table_row('原部署',base),table_row('冻结组合',arm),'',
    f"配对精确检验双侧 p={a['paired_exact_p']:.4g}。仅能把这 300 对的整体差归给冻结组合，单组件的独立对照为上面的 24 个开局。两版按逐局相同种子、出生阵容和原生初态对齐，还核对首次改令前的团队可见状态、动作、回放及轨迹哈希。平局计入分母。",'',
    '组合距 80% 的目标还差 44 个胜局，本轮保持原部署。后续的开发样本应分别涵盖援兵是否已经有自己的射击任务、移动后能否保住自己，以及前排是否实际等到了来自同一目标的支援。']
    actor_check=read(HERE/'dev_actor_checks.json')
    binding=read(HERE/'assignment_factorial_dev.json')
    lines+=['','## 可直接交给上层的开发局反馈','',
        '以下四个开局均属于开发集。前两局检查同一任务里谁真正需要改动作，后两局检查执行者和敌方目标是否可以互换。','',
        '**281100016，第 8 拍。** 前方跳虫 u0 和增援刺蛇 u1 绑定敌刺蛇 e1。u0 从北移改为停止，u1 从西移改为东移。u1 起始仅 42.44 血，旧路线四拍后仍有 30.99 血，新路线下阵亡，原胜变负。修订后 u1 的原路径获保留，另派 u4 支援 e2。u1 四拍仍有 30.99 血，整局仍负。单看保住一名援兵会高估改进。','',
        '**281100023，第 14 拍。** 跳虫 u2 和刺蛇 u4 绑定只有 13.14 血的敌爆虫 e4。实际只有 u2 从攻击 e4 改为东移，u4 继续射击。下一拍两支 e4 都剩 1.27 血，第 16 拍两支 u2 都已阵亡，第 18 拍两支 u4 都剩 55.39 血。整局由负转胜，现有局部证据不足以归因为保住伤员或增加队友当拍输出。','',
        '| 开发开局 | 单改前方队员 | 单改援兵 | 两人都改 |','|---|---|---|']
    labels={'win':'胜','loss':'负','draw':'平'}
    for seed,results in actor_check.items():
        branches=results['branches']
        def fmt(who):
            return ' / '.join(labels[branches[who+'_'+d]['outcome']] for d in ('one','window'))
        lines.append(f"| {seed} | {fmt('actor')} | {fmt('helper')} | {fmt('both')} |")
    lines+=['','每格依次为只改首次一拍和执行完整技能窗口的整局结果。随后均交回四拍推演部署。','',
        '**交叉更换友方与敌靶。** 两个开发前缀中，两只刺蛇在八个循环内就绪且都能合法指定两个可见目标。只在这一拍指定所选刺蛇攻击所选敌人，其他单位维持原令。四支之前的状态和动作均逐拍一致。每格给出实际改令人次、所选单位随后四拍的发射信号数及整局胜负。','',
        '| 开局与步 | 原绑定 | 只换友方 | 只换敌靶 | 两者都换 |','|---|---|---|---|---|']
    for seed,row in binding.items():
        def show(v):
            return f"{v['chosen'][0]}→{v['chosen'][1]}，{len(v['changed_units'])} 改／{v['actor_firing_signals4']} 发／{labels[v['out']]}"
        lines.append('| '+f"{seed} 第 {row['step']} 拍"+' | '+' | '.join(show(row['arms'][k]) for k in ('ae','be','af','bf'))+' |')
    lines+=['','发射信号来自己方武器冷却重启，只能确认射手开过火。目标受伤与否、伤害是否由该射手造成须另核对。小规模分支用于提出后续开发问题。']
    (HERE/'虫族双线结果.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':write()
