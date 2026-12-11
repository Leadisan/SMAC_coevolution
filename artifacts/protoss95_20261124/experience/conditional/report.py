from collections import Counter
from pathlib import Path
import json,os
H=Path(__file__).resolve().parent
ROOT=H.parents[3]
def rd(x):return json.loads((H/x).read_text())
def loc(p):return os.path.relpath((ROOT/p).parent,H)
def label(a):
    if a=='control':return '原令'
    return f"射手{a[1]}／敌靶{a[3]}／"+('本拍' if a[5]=='0' else '延迟一拍')
def md_tree(tr,prefix=''):
    if 'arm' in tr:return [f"- {prefix or '全部机会'} → {label(tr['arm'])}（训练支持 {tr['train_n']} 局）"]
    fld=tr['field']
    names={'stage':'决策步','own_n':'己方剩余人数','visible_n':'可见敌人数','shared_n':'两人共同可攻击目标数','return_gap':'两敌覆盖我军人数差','target_hp_gap':'敌靶0减敌靶1的血盾差'}
    for i in range(2):
        names.update({f'gun{i}_cooldown':f'射手{i}冷却',f'gun{i}_hp_fraction':f'射手{i}血盾比例',f'gun{i}_enemy_cover':f'覆盖射手{i}的可见敌人数',f'gun{i}_direct':f'射手{i}原令为点敌',f'gun{i}_on_threat':f'射手{i}原令点敌靶0',f'gun{i}_giant':f'射手{i}为巨像'})
    key=names[fld];p=(prefix+' 且 ') if prefix else ''
    return md_tree(tr['left'],p+f'{key}≤{tr["threshold"]:g}')+md_tree(tr['right'],p+f'{key}>{tr["threshold"]:g}')
def main():
    data=rd('matrix.json');training=rd('training_result.json');tree=rd('tree.json');val=rd('validation_result.json');vrows=rd('validation_games.json')
    lines=['# 神族残局是谁动、打谁、何时动','','取己方剩二至四名队员后的首个公开机会。任务要求两名射手都能合法攻击相同的两个敌人、目标均在真实武器范围，且两人冷却不超过 15 个游戏循环。射手0是两人中较快就绪者，同冷却优先血盾比例较高者；敌靶0是能覆盖最多队友的那名共同敌人，敌靶1是其他共同敌人中血盾最低者。固定两名射手与两名敌人，本拍或让原规则实际执行一拍后再重判。所选人/靶若已失联、死亡或失去范围，保留原令。每局最多改一个单位一拍，然后交回原控制器。','','## 开发复演','','历史 282 个开发开局中有 134 个合格窗口（98 胜、35 负、1 平）。每个窗口构成 2×2×2 个候选加原令，共 1,072 个候选结果；492 个真正可能改变命令的分支都从原生开局重建。其他方案与原命令相同或延迟后无法执行，留作原结果。另每隔 13 个案例实际重跑原令核对。回看原生首帧时发现开发种子 271200033 与一条历史留出胜局首帧摘要相同，审计保留该局。拟合和下面训练统计剔除此局，实际为 133 个机会。对每条改令核对前缀公开状态、完整基线命令、行动者和绑定敌靶。','','| 候选 | 133 个拟合机会的胜局 | 挽回／丢胜 | 实际改令局 |','|---|---:|---:|---:|']
    for a,m in training['scores'].items():
        changed=sum(a in r['branches'] for r in data if r['seed'] not in training['removed_initial_overlap'])
        lines.append(f"| {label(a)} | {m['wins']} | {m['rescue']}／{m['cost']} | {changed} |")
    old=json.loads((H.parent/'development_pairs.json').read_text())
    prior_saves={int(seed) for seed,row in old.items() if row['baseline']=='loss' and any(a['outcome']=='win' for a in row['alternatives'])}
    current_saves={r['seed'] for r in data if r['outcome']=='loss' and 'win' in r['outcomes'].values()}
    previous_losses=sum(r['baseline']=='loss' for r in old.values())
    lines.append(f"\n35 个带窗口的原败局中，事后至少有一个单拍动作能翻胜的有 {len(current_saves)} 局，其中 {len(current_saves-prior_saves)} 局是此前测试库未救回的。合并原有替代部署和本轮逐局最优单拍，共为 59 个原败局中的 {len(current_saves|prior_saves)} 个找到过赢法，余 {previous_losses-len(current_saves|prior_saves)} 个仍需探索其他动作或窗口。这是逐局事后可达性；部署时需在未知结局下凭可见特征选对动作。")
    if current_saves-prior_saves=={272300074,272300089}:
        for seed,description in [
            (272300074,'第22拍，追猎者 u4 从满血狂热者 e3 转向9血 e2。原版和候选都只有这一个敌人从观测中消失，原生循环175均发生唯一敌方狂热者阵亡。u4 起始冷却4.56，下一拍原版为25.62，改令分支为0，到第24拍才升到23.97。获胜的 u4 这一拍实际没有开火。两支后续连续八拍全队命令相同，直到第31拍又有两个单位改令。'),
            (272300089,'第13拍，追猎者 u4 从95血的 e3 转向1血的 e4。两支均仅该敌人从观测中消失，原生循环102均有唯一敌方狂热者阵亡。两支 u4 冷却均从0重启，下一拍分别为21.78、28.35。第15拍另一名敌人 e2 的血盾从原版150变为137。')]:
            r=next(row for row in data if row['seed']==seed)
            winner=next(a for a,outcome in r['outcomes'].items() if outcome=='win')
            lines.append(f"\n开发 {seed}。{description} 八种设置仅此一条整局翻胜。[原录像]({loc(r['path'])}/episode.SC2Replay) · [改令录像]({loc(r['trials'][winner]['path'])}/episode.SC2Replay)")
        lines.append('\n两场比赛中，转向残血敌人的动作有整局因果证据，但两支击杀时刻相同。要解释获胜机制，还需验证被改变的开火节奏、位置及后段交战。')
    lines+=['','## 只改变一个因素，能不能翻胜','','每一行固定另外两个因素，比较一对候选的整局结局。未触发替代命令的支线保留原令。','',
            '| 因素 | 第一设置 | 第二设置 | 第一没赢→第二胜 | 第一胜→第二没赢 |','|---|---|---|---:|---:|']
    for k,m in training['one_factor'].items():
        x,y=k.split('_');lines.append(f"| "+{'actor':'谁执行','target':'打哪个敌人','delay':'本拍或下一拍'}[m['dimension']]+f" | {label(x)} | {label(y)} | {m['rescue']} | {m['cost']} |")
    lines.extend(['','## 冻结的条件树','',*md_tree(tree),''])
    tr=training['tree_train'];o=training['leave_panel_out']
    lines.append(f"拟合样本原有 {tr['baseline_wins']} 胜，按树选择变为 {tr['wins']} 胜（挽回 {tr['rescue']}、丢掉 {tr['cost']}）。整批历史开发来源轮流留出为 {o['wins']}/{o['n']}，原 {o['baseline_wins']}，挽回 {o['rescue']}、丢掉 {o['cost']}。")
    lines+=['','## 全新完整对局','', '预先登记三个自然开局组，各 40 局。没有机会也完整评估并计入分母。挑出的固定指令和树在读取三个结果前冻结。','',
            '| 部署 | 原胜／新胜（每组40） | 总胜／120 | 挽回／丢胜 | 合格窗口／真改令 |','|---|---|---:|---:|---:|']
    for a,group in val.items():
        if a=='initial_audit':continue
        m=group['all'];blocks='、'.join(f"{group[s]['baseline_wins']}/{group[s]['wins']}" for s in ('valid1','valid2','valid3'))
        lines.append(f"| {'条件树' if a=='learned' else label(a)} | {blocks} | {m['wins']} | {m['rescue']}／{m['cost']} | {m['opportunities']}／{m['changed']} |")
    independent=val['initial_audit']
    result=val['learned']['all']; static=val[training['static']]['all']
    lines.append(f"\n120 个新种子对应 {independent['distinct_in_new']} 个不同原生首帧；与既有归档重复的首帧有 {len(independent['overlap_seeds'])} 个。条件树对原部署的完整胜率为 {result['wins']/120:.1%} 对 {result['baseline_wins']/120:.1%}，精确配对检验 p={result['exact_p']:.3g}。固定指令 p={static['exact_p']:.3g}。")
    positive=result['wins']>result['baseline_wins'] and result['exact_p']<.05
    lines.append('条件树达到本轮配对改善标准，仍需正式独立复测。' if positive else '本轮独立对局没有确认条件树能提高整局胜率，保留原部署。')
    index={r['seed']:r for r in data}
    shown=set()
    for n,a in [('换人','actor'),('换敌靶','target'),('早一拍或晚一拍','delay')]:
        changed=rd(a+'_contrasts.json');case=next((r for r in changed if r['seed'] not in shown and 'win' in r['result']),None)
        if not case:continue
        r=case;shown.add(r['seed']);x,y=r['paths']
        original=index[r['seed']]
        def actual(a):
            diff=original['branches'].get(a)
            return f"第{diff[0]}拍 u{diff[1]} 改点 e{diff[2]-6}" if diff else '沿用原令'
        lines.append(f"\n开发例 {r['seed']} 第 {r['anchor']['step']} 拍，原结局为 {original['outcome']}。改变{n}，绑定为我方 {r['anchor']['actors']} 对可见敌人 {r['anchor']['targets']}。{label(r['first'])}（{actual(r['first'])}）得 {r['result'][0]}，{label(r['second'])}（{actual(r['second'])}）得 {r['result'][1]}。[第一个原生回放]({loc(x)}/episode.SC2Replay) · [第二个原生回放]({loc(y)}/episode.SC2Replay)")
        for branch in (r['first'],r['second']):
            if branch not in original['trials']:continue
            baseline,alt=original['trials'][branch]['local']
            def end_hp(frame):
                value=frame['target_hp_after']
                return '离开记录' if value is None else str(value)
            lines.append(f"\n{actual(branch)} 后取最多四拍。原令与此分支中，行动者的武器冷却分别重启 {baseline['actor_cd_restarts']} 次和 {alt['actor_cd_restarts']} 次，所点敌靶在窗口结束时的可见血盾分别为 {end_hp(baseline)} 和 {end_hp(alt)}。目标离开记录时，仅凭此窗口无法区分失去可见性与阵亡。")
    lines+=['','以下是全新开局中树改变胜负的全部场次。','',
            '| 组／场 | 种子 | 选中哪一支 | 首改拍与单位 | 原／新 | 录像 |','|---|---|---|---|---|---|']
    for row in vrows:
        a=row['arms']['learned']
        if row['outcome']==a['outcome']:continue
        lines.append(f"| {row['split']}/{row['scene']:03} | {row['seed']} | {label(a['selected'])} | {a['diff']} | {row['outcome']}/{a['outcome']} | [原]({loc(row['path'])}/episode.SC2Replay) · [新]({loc(a['path'])}/episode.SC2Replay) |")
    lines+=['','[所有分支的每局结果、指令与冷却证据](matrix.json) · [所有新开局及首个实际分歧](validation_games.json) · [训练与验证划分](protocol.json)']
    (H/'角色目标时机配对复验.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
