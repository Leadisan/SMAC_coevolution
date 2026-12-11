"""Print the inspected evaluation appendix from completed development and fresh audits."""
from collections import Counter
from prepare import HERE, PLANS, KINDS, SEEDS, read

LIB = {'parent':'父策略 v8','control':'普通续训 v16','revised':'修复续训 v16'}
P = {'injured':'P1','old':'P0'}


def render():
    audits={s:read(HERE/f'{s}_audit.json') for s in ('development','fresh')}
    cards={s:read(HERE/f'{s}_cards.json') for s in audits}
    fresh=cards['fresh']
    arm_rows=fresh['arms']
    r=arm_rows['injured_revised']
    ordinary=arm_rows['injured_control']
    parent=arm_rows['injured_parent']
    doc=['# 追猎者续训的原生整局与动作核验','',
         f"在新的 16 个留出场景上，P1 修复续训策略有 {r['move_windows']} 次调用提交了冷却移动，其中 {r['eligible_windows']} 次随后仍有机会攻击原绑定目标，{r['successful_windows']} 次提交该攻击并观察到冷却重置。三个固定训练种子共触发 {r['invocations']} 次调用。普通续训相应为 {ordinary['successful_windows']} 次成功、{ordinary['move_windows']} 次移动、{ordinary['invocations']} 次调用。父策略为 {parent['successful_windows']} 次成功、{parent['move_windows']} 次移动、{parent['invocations']} 次调用。分种子结果见下表。[独立集逐局审计](fresh_audit.json)","",
         '## 设计与口径','',
         '开发 8 个和留出 16 个独立场景，场景与 SC2 种子均与先前 233 份清单中的 1,921 个场景以及本轮训练清单互斥。完赛后对所有历史 JSON 按清单结构复查，另找到 32 个历史场景，合计 234 份清单、1,953 个场景，仍无交集。每个场景共享原生规则对照，再分别运行三个种子的三套下层策略与两种门槛。P0 允许有合法攻击目标、冷却大于 8 游戏循环的追猎者启动。P1 额外要求该单位有效血盾比例不超过 0.8。两种门槛都最多接管同一单位 4 个决策步。同一场景各臂的胜负按完整对局配对。GLM 在开发集为父与修复策略选 P1，为普通续训选 P0。所有留出运行均在选择冻结后启动。[协议](protocol.json) · [开发清单](development_manifest.json) · [留出清单](fresh_manifest.json) · [历史清单补查](historical_supplement.json) · [部署收据](../model/deploy/frozen.json)','',
         '移动指本次调用首次在冷却大于 8 时提交合法移动指令。有机会指此后同一次调用内，绑定单位冷却不超过 8 且原目标攻击合法。成功须由该单位提交对原目标的攻击，并在下一观测中看到该单位冷却重置。该指标无法确认目标是否受到伤害。停止或移动指令后观察到的冷却重置单独计数。首次可攻步可以是退出步，退出步上的动作仍归下层策略。各臂会抵达不同状态，条件成功率必须同移动频率、成功次数及整局胜负一起阅读。[窗口分析](behavior.py) · [开发审计](development_audit.json)','',
         '## 完整对局','',
         '| 数据集 | 门槛 | 父 v8 胜局 | 普通续训胜局 | 修复续训胜局 | 修复较普通的增胜/失胜 | 纯规则胜局 |',
         '|---|---|---|---|---|---|---:|']
    for split in audits:
        c=cards[split]
        for plan in PLANS:
            w=[' / '.join(map(str,c['arms'][f'{plan}_{k}']['wins'])) for k in KINDS]
            key=f'{plan}_revised_minus_control'
            pairs='，'.join(f'{x}/{y}' for x,y in c['paired'][key]['gained_lost'])
            doc.append('| '+' | '.join([('开发' if split=='development' else '留出')+f"（每种子 {c['scenarios']} 局）",P[plan],*w,pairs,str(c['rule_wins'])])+' |')
    doc+=['','种子依次为 171、172 和 173。三个策略种子重复同一批场景，纯规则每场景只运行一局。每一对策略保留未胜平局、无调用场景和失胜场景。按场景平均三个固定种子的胜率差并重采样 20,000 次。下表给出经验重采样区间。P1 两个比较在 16 个场景中各自均无胜负分歧，重采样恒为零。按独立同分布场景的二项模型，任一固定种子发生胜负分歧的场景比例，其单侧 95% 精确上限仍为 17.1%。[配对明细与区间](fresh_audit.json)','',
          '| 留出集比较 | 各种子增胜/失胜 | 胜率差，百分点 | 按场景重采样 95% 区间，百分点 |','|---|---|---:|---|']
    for plan in PLANS:
        for b in ('control','parent'):
            q=fresh['paired'][f'{plan}_revised_minus_{b}'];l,u=q['fixed_seed_scenario_bootstrap95']
            pairs='，'.join(f'{x}/{y}' for x,y in q['gained_lost'])
            doc.append(f"| {P[plan]} 修复相对{LIB[b]} | {pairs} | {100*q['avg_win_difference']:+.1f} | [{100*l:+.1f}, {100*u:+.1f}] |")
    doc+=['','## 留出场景上的冷却移动与返回攻击','',
          '| 门槛 | 执行器 | 调用 | 冷却移动 | 随后原目标可攻 | 首次可攻步停止 / 原目标攻击 | 成功窗口 | 分种子成功/机会/移动 | 无调用局 / 无可攻窗口局（48 局） |',
          '|---|---|---:|---:|---:|---|---:|---|---|']
    for plan in PLANS:
        for lib in KINDS:
            a=fresh['arms'][f'{plan}_{lib}'];q=a['first_eligible_choice_counts']
            by='，'.join('/'.join(map(str,vals[:3])) for vals in a['per_seed_success_eligible_moved_invocations'])
            doc.append(f"| {P[plan]} | {LIB[lib]} | {a['invocations']} | {a['move_windows']} | {a['eligible_windows']} | {q['stop']} / {q['bound_attack']} | {a['successful_windows']} | {by} | {a['no_invocation_games']} / {a['no_eligible_games']} |")
    doc += ['','P1 移动后的每个绑定目标可攻步都计入下表，同一调用可贡献多个步。原生执行在就绪攻击伴随重置时结束本次调用，因此成功步按定义都落在退出行。','',
            '| P1 执行器 | 步的位置 | 可攻步 | 停止 | 移动 | 攻击原目标 | 攻击其他目标 | 原目标攻击伴随重置 | 停止或移动伴随重置 |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for k in KINDS:
        t=Counter()
        for seed in SEEDS:
            t.update(audits['fresh']['arms'][f'injured_{k}_{seed}']['counts'])
        for pref,stage in [('eligible_pre_exit','退出前'),('eligible_exit','退出步')]:
            vals=[t[pref+'_'+key] for key in ('steps','stop','move','bound_attack','other_attack','bound_reset','reset_without_attack')]
            doc.append('| ' + ' | '.join([LIB[k],stage,*map(str,vals)]) + ' |')
    doc += ['','全部可攻步的动作、首次可攻步动作、退出步和退出前动作，均可在逐局计数中复核。首次移动后没有合法绑定攻击机会的窗口也进入调用和移动分母。[留出能力卡](fresh_cards.json) · [开发能力卡](development_cards.json) · [留出局部率差及场景区间](fresh_rates.json)','',
            '## 原生审计','']
    acks=Counter()
    for au in audits.values():
        for arm in au['arms'].values():
            acks.update(arm['native_submissions'])
    doc.append(f"开发完成 {audits['development']['games']} 局，留出完成 {audits['fresh']['games']} 局，共 {sum(a['game_steps'] for a in audits.values()):,} 个联合步、{acks['accepted']:,} 个获接受的单位指令和 {acks['dead_noop']:,} 个阵亡单位空动作。逐局核对 SC2 4.10.0.75689 的原生回放、跟踪事件、游戏帧数、开局哈希、动作掩码、观察错误与进程退出。配对轨迹首次动作分歧之前及分歧步的观测哈希均相同。全部场景共保留 {sum(a['failed_attempts'] for a in audits.values())} 次失败尝试。[执行文件哈希](execution_freeze.json) · [逐局记录与回放](games)")
    with (HERE/'REPORT.md').open('x') as f:f.write('\n'.join(doc)+'\n')


if __name__=='__main__':
    render()
