"""Readable tables from P7 frozen outcomes and independent counts."""
from replicate7 import Y,Z,read
fmt=lambda r:f"{r['wins']:,}/{r['n']:,} ({r['pct']:.2f}%)"
ci=lambda pair:f"[{pair[0]:+.2f}, {pair[1]:+.2f}]"
def build(root):
    c=root==Y
    x=read(root/'outcomes.json');r=read(root/'replication.json');cost=read(root/'costs.json')
    out=['# '+('Craftax-Coop' if c else 'SMACv2')+' 第七轮详细结果','[结果解读](REPORT.md) · [事前方案](protocol.md) · [机器可读结果](outcomes.json) · [复算](replication.json)']
    def table(header,items):
        out.append('| '+' | '.join(header)+' |\n|'+'---|'*len(header)+'\n'+'\n'.join('| '+' | '.join(map(str,values))+' |'for values in items))
    def row(k):return ('f' if k.isdigit() else '')+k
    keys=['00','10','01','11','open','early','ppo']+(['stats']if c else [])
    out.append('## 成功数与成功率')
    if c:
        out.append('每组共 16 个训练种子，各含两种矿工起点和 2,048 个共享留出布局。能力偏移沿用相同几何布局。')
        table(['组别','第 1 轮','第 2 轮','第 3 轮','能力偏移'],[[k,*[fmt(x['id'][row(k)+str(i)])for i in range(1,4)],fmt(x['ood'][row(k)+'3'])]for k in keys])
        out.append('每种偏移 16,384 局，前两列矿工起点各 32,768 局。表中均为百分比。')
        table(['组别','早期矿工','后期矿工','慢矿工','慢采集者','均变慢','额外木材'],[[k,*['%.2f'%x['id'][row(k)+'3'][j]for j in ['early','late']],*['%.2f'%x['shifts'][str(t)][row(k)+'3']['pct']for t in range(1,5)]]for k in keys])
    else:
        out.append('训练重复依次为 3、3、2 次。同一历史检查点的起点行包含重复部署。每个近远或兵种子集占主面板的一半。')
        table(['组别','主面板','3s2z 迁移','近胜','远胜','追猎者先锋胜','狂热者先锋胜'],[[k,fmt(v),fmt(x['ood']['totals'][k]),v['near'],v['far'],v['stalker'],v['zealot']] for k,v in x['id']['totals'].items() if k in x['ood']['totals']])
        table(['组别','起点 8100 (%)','起点 8200 (%)','起点 8300 (%)','8 个训练种子各自胜数（分母 80）'],[[k,*['%.2f'%m for m in v['per_checkpoint']],', '.join(map(str,v['by_seed']))]for k,v in x['id']['totals'].items()])
    out.append('## 配对比较')
    out.append('vs 表示 11 减对应组。抢回与丢失分别计算同一配对中仅 11 成功与仅对照成功的次数。交互项为 11−10−01+00。差值与区间均用百分点。正负计数单位为训练种子，平局省略。每项主比较另给出 99.167% 区间，在各环境内分别做六项 Bonferroni 校正。辅助比较只给普通 95% 区间。')
    def effects(heading,q):
        out.append('### '+heading)
        table(['比较','差值','95% 区间','校正区间','抢回 / 丢失','正 / 负']+([]if c else ['等权起点差值']),[[k,f"{v['pp']:+.2f}",ci(v['ci95']),ci(v['adjusted'])if 'adjusted'in v else '—',f"{v['saved']} / {v['lost']}"if 'saved'in v else '—',f"{v['positive']} / {v['negative']}"]+([]if c else [f"{v['equal_block_pp']:+.2f}"]) for k,v in q.items()])
    effects('主比较',(x if c else x['id'])['primary'])
    out.append('T_alone 和 D_alone 分别相对 00。T_mean 与 D_mean 对另一个通道的两个水平等权平均。sharedVsPPO 为 00 减全员 PPO。关闭项均为完整部署减关闭后的部署，模型参数不变。switch_interaction 为冻结模型四种开关的交互差。')
    if c:
        out.append('withoutD 关闭第 2、3 轮新增技能的输出。withoutBoth 同时关闭 T 和这些输出，withoutAll 再关闭首轮技能。withoutLast 只关闭末轮新增输出。keepPreviousT 恢复第二轮战术。preT2 和 preT3 在新一轮训练前只替换战术，feedback2 为第二轮双通道减无新反馈，R2vs 各项也取第二轮。')
    else:out.append('noD 关闭第 2、3 轮新增技能的输出，neither 同时关闭 T 和这些输出。')
    effects('主面板辅助分析',(x if c else x['id'])['secondary'])
    if c:effects('第二轮同一份方案拆分，补充复算',r['r2'])
    effects('迁移面板，辅助分析',x['ood_contrasts'] if c else {**x['ood']['primary'],**x['ood']['secondary']})
    out.append('## 轨迹事件')
    if c:
        out.append('同一局可能计入多个事件。交铁未成剑为收到铁但没制剑。')
        table(['组别','木到矿工','升级','采铁','交铁','交铁未成剑','双供木','战士给矿工','采集给矿工','采集给战士','制剑'],[[k,*[v[j]for j in 'wood_to_miner pick mined delivery delivered_loss double_supply w_to_m f_to_m f_to_w forged'.split()]]for k,v in r['events'].items()if k in [row(a)+'3'for a in keys]+['base','f111','f112','preT2','preT3','withoutT','withoutD','withoutBoth']])
    else:
        out.append('会合为己方首次减员前，先锋与至少一名队友相距至多 6 格。共同攻击为会合当步或以后、首次减员前两者同一步选择攻击同一目标。事件会受策略影响。')
        table(['面板','组别','会合','共同攻击','经共同攻击获胜','其余获胜','总胜'],[[tag,k,*[v[j]for j in 'link joint win_after_joint win_without_joint wins'.split()]]for tag in ['id','ood']for k,v in x[tag]['totals'].items()])
    out.append('## 学习与调用核对')
    out.append('新技能可区分表示至少一次在合法动作间给出不同特征值。'+('这里以开发集贪心轨迹计。'if c else '这里以训练轨迹计。')+'有更新表示新技能中至少一列权重有变化。这两项都不能单独证明对团队有益。')
    table(['组别及轮次','新技能','新技能可区分','新技能有更新','技能总数','有战术的队伍'],[[k,v['new' if c else 'add'],v['new_exposed'],v['new_updated'],v['all_skills' if c else 'library'],v['teams_with_T']]for k,v in r['programs'].items()])
    out.append('每条逻辑路径各计一次共享历史。下表各行有重叠，实际去重请求见 [账本](costs.json)。全员 PPO 与统计规则不调用大模型。')
    table(['组别','逻辑调用','每队平均输入 token','每队平均输出 token','采用新技能合计','采用战术规则合计'],[[k,v['calls'],v['mean_input_per_team'],v['mean_output_per_team'],v['enabled_new'],v['enabled_tactical']]for k,v in cost['per_arm'].items()])
    (root/'TABLES.md').write_text('\n\n'.join(out)+'\n')
if __name__=='__main__':
    for folder in (Y,Z):build(folder)
