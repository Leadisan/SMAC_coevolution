from study import *
def percent(x):return f'{100*x:.2f}%'
def delta(p):return f"{p['net_points']:+.2f}个百分点（按局配对95%区间 {p['paired_bootstrap95_points'][0]:+.2f} 至 {p['paired_bootstrap95_points'][1]:+.2f}，双侧精确 p={p['paired_p']:.3f}）"
if __name__=='__main__':
    needed=['holdA_formal.json','holdA_round2_vs_round1.json','two_round_partition.json','new_development_full_games.json']
    data={k:native.read(HERE/'reports'/k) for k in needed}
    official=data[needed[0]];previous=data[needed[1]];total=official['pooled'];prior=previous['pooled'];pk=data[needed[2]]
    assert total['new']==prior['new'] and pk['distinct_native_formal_initial_states']==600
    sec=['## 第二轮','', '在另外300个全新自然地图开局上，原87%部署、首轮部署和二轮部署分别运行全部300局，共900个真实游戏。三个对照臂在每个开局的初始状态和随机种子一致。', '', '| 环境种子起点 | 旧部署胜／100 | 首轮胜／100 | 二轮胜／100 | 二轮相对旧版新增／失去胜局 | 二轮相对首轮新增／失去胜局 | 二轮平局 |','| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for k,seed in [('holdA',271310000),('holdB',271311000),('holdC',271312000)]:
        a=official['per_seed'][k];b=previous['per_panel'][k]
        sec.append(f"| {seed} | {a['old']} | {b['old']} | {a['new']} | {a['gains']}／{a['losses']} | {b['gains']}／{b['losses']} | {a['draws']} |")
    sec+=['',f"合并300个开局，旧部署 {total['old']}/300，首轮 {prior['old']}/300，二轮 **{total['new']}/300（{percent(total['win_rate'])}）**。二轮胜率95% Wilson区间为 {percent(total['wilson95'][0])} 至 {percent(total['wilson95'][1])}。相对旧部署 {delta(total)}。相对首轮 {delta(prior)}。两轮正式复测共有600个互异的原生初始状态和600个独立环境种子。",'','[第二轮三段相对旧部署](reports/holdA_formal.json) · [第二轮与首轮同盘直接复测](reports/holdA_round2_vs_round1.json) · [训练与两轮正式划分审计](reports/two_round_partition.json)','', '### 开发集复验与部署判断','']
    dev=data[needed[3]]['models']
    for key,label in [('graduate','加上三兵接敌和残局技能'),('bounded_team','限制孤立目标接敌与受击者转向的条件'),('cost_team','补上血盾和撤步代价条件')]:
        r=dev[key];stage='前48个' if key!='cost_team' else '后48个'
        sec.append(f"- {label}在{stage}新开发开局中，首轮 {r['old']}/{r['n']}，候选 {r['new']}/{r['n']}，{r['changed_actions']}局出现动作分歧，新增{r['gains']}胜、失去{r['losses']}胜。")
    sec+=['','开发诊断用过的第29局单列。最后一个候选的开发复验只统计第49至96局。[完整开发配对](reports/new_development_full_games.json)','']
    if total['new']<271:sec.append('本轮首要指标未达到严格超过90%所需的271/300。')
    else:sec.append('本轮二轮候选在该300局样本中超过90%。')
    if total['net_points']<=0 or total['paired_bootstrap95_points'][0]<=0:sec.append('相对旧部署的独立成对结果未确立整体胜率提升，保留既有部署与单动作机制证据。')
    else:sec.append('在这300个新开局上，二轮相对旧部署的成对改进区间整体高于零。')
    f=HERE/'正式结果.md';old=f.read_text().split('\n## 第二轮\n')[0].rstrip();f.write_text(old+'\n\n'+'\n'.join(sec)+'\n')
    import re
    assert all((HERE/x).is_file() for x in re.findall(r'\]\(([^)]+)\)',f.read_text()))
    print(total,prior)
