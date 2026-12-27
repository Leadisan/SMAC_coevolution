from common4 import *
import csv
read=lambda name:list(csv.DictReader((W/name).open(encoding='utf-8-sig')))
q=load(W/'outcomes.json')
rows=read('events.csv')
pr=read('programs.csv')
line=[]
def add(x=''):line.append(x)
def table(head,vals):
    add('|'+head+'|')
    add('|---'+'|---:'*head.count('|')+'|')
    for row in vals:add('|'+'|'.join(map(str,row))+'|')
    add()
labels={'f00':'00 只看起点','f01':'01 仅末轮','f10':'10 仅第二轮','f11':'11 持续更新','foreign':'替换为异队新轨迹','m00':'重放 00','m01':'重放 01','m10':'重放 10','m11':'重放 11','twin':'同种子异阶段 11','otherstage':'异种子异阶段 11','ppo':'全员 PPO','stats':'统计规则'}
add('# Craftax-Coop P6 · 完整统计表')
add()
add('每个主方法每轮评测 65,536 局。以 16 个起点种子对及 2,048 个共享布局独立重采样。两种矿工条件作为同一种子的配对观测。能力迁移按四个配置分层重采样。重放循环涉及不同队伍之间的依赖，相关区间只作描述。干预和其余次要比较也只作探索性解释。')
add()
add('## 1. 逐轮结果')
add()
pc=lambda x:f"{x['pct']:.2f}"
id0=q['id']
add(f"共同起点成功 {id0['base']['wins']:,} 局，制剑率 {pc(id0['base'])}%。表内数值为百分数。早期和后期各 32,768 局。")
add()
table('方案|第一轮|第二轮|第三轮|第三轮成功局|早期矿工|后期矿工|迁移合计',[[labels[a]]+[pc(id0[a+str(i)])for i in (1,2,3)]+[id0[a+'3']['wins'],f"{id0[a+'3']['early']:.2f}",f"{id0[a+'3']['late']:.2f}",pc(q['ood'][a+'3'])] for a in ARMS])
add('## 2. 成对差值')
add()
add('差值单位为百分点。仅第一小表最后一列采用三项 Bonferroni 校正，重采样 20,000 次。正负种子对按两种矿工的均值统计。挽回和丢失为与指定对照相反的胜负局数。平均效应与交互项不列翻转。')
add()
comparisons={'f01':'11 − 01','f00':'11 − 00','f10':'11 − 10','early':'第二轮更新的平均效应','late':'第三轮更新的平均效应','interaction':'11 − 10 − 01 + 00','early_only':'10 − 00','late_only':'01 − 00','one_early_late':'10 − 01','vs_ppo':'11 − PPO','vs_stat':'11 − 统计','vs_m11':'11 − 重放 11','vs_foreign':'11 − 异队轨迹','vs_twin':'11 − 同种子异阶段 11','same_stage_advantage':'重放 11 − 同供体异阶段 11','transferred_feedback':'重放 11 − 重放 00','transferred_early':'重放 11 − 重放 01','transferred_late':'重放 11 − 重放 10','matched_vs_ppo':'重放 11 − PPO','matched_vs_stat':'重放 11 − 统计','specificity':'本队 11−00 减重放 11−00','own_pre':'00 − 重放 00','vs_all_off':'11 − 关闭所有附加输出','vs_new_off':'11 − 关闭新输出','vs_old_off':'11 − 关闭旧输出','vs_previous_gate':'11 − 恢复旧适用条件','vs_m_all_off':'重放 11 − 关闭所有附加输出','residual_interaction':'旧新附加输出的交互差','ppo_without_residual':'11 关闭附加输出 − PPO','matched_without_residual':'重放 11 关闭附加输出 − PPO','first':'第一轮本队 − 重放','second':'第二轮新反馈 − 无新反馈','second_matched':'第二轮重放新反馈 − 重放无新反馈','second_foreign':'第二轮本队 − 异队轨迹'}
def ci(b):return f'[{b[0]:+.2f}, {b[1]:+.2f}]'
for cat,title in [('primary','主比较'),('secondary','次要比较与干预'),('ood_contrasts','队友配置迁移')]:
    add('### '+title);add()
    primary=cat=='primary'
    def row(k,v):return [comparisons[k],f"{v['pp']:+.2f}",ci(v['ci95']),f"{v['positive']}/{v['negative']}",f"{v['saved']}/{v['lost']}"if 'saved'in v and k!='residual_interaction'else '—']+([ci(v['adjusted'])] if primary else [])
    table('比较|差值|95% 区间|正 / 负|挽回 / 丢失'+('|校正区间' if primary else ''),[row(k,v)for k,v in q[cat].items()])
add('## 3. 每种迁移条件')
add()
add('每列 16,384 局，复用留出的地图。每格为成功率百分数。战士多一份木材可以降低任务难度。')
add()
table('方法|矿工减速|采集者延迟|两者同时|备用木材',[[labels[a]]+[pc(q['by_flag'][i][a+'3'])for i in '1234']for a in ARMS])
add('## 4. 阶段到达与分工')
add()
add('同分布末轮贪心部署时，曾发生过该事件的对局比例，单位为 %。两种供给路线可能在同一局出现。')
add()
def event(a,k):return f"{sum(int(v[k])for v in rows if v['panel']=='id' and v['variant']==a+'3')/655.36:.2f}"
table('方法|5 步内供木|升级|12 步内采铁|采铁|交铁|交铁后未制剑|重复供木|战士给矿工木材|采集者给矿工木材|采集者给战士木材',[[labels[a]]+[event(a,k) for k in ['early_supply','pick','early_mine','mined','delivery','delivered_loss','double_supply','w_to_m','f_to_m','f_to_w']]for a in ARMS])
add('## 5. GPT 程序的实际使用')
add()
add('按每轮 32 支队伍求和。可区分指该程序至少一次改变合法候选动作间的特征差异。更新指该列在该轮的参数变化范数大于零。两者都不能替代独立技能验收。')
add()
def total(a,t,k):return sum(int(v[k])for v in pr if v['variant']==a and int(v['period'])==t)
table('方案|轮次|新程序|新且可区分|改动旧程序条件|改动旧奖励|累计可区分|更新列|总列',[[labels[a],t]+[total(a,t,k)for k in ['added','effective_new','changed_gate','changed_reward','distinct','updated','features']]for a in PLAN for t in [1,2,3]])
add('## 6. 计算预算')
add()
add('每条路径每队 3 次决策及 165,888 个增量联合环境步。下表每组共 32 支队伍，重复历史只在线请求一次。每队输入与输出为该路径上的 token 数均值。')
add()
table('组别|逻辑调用|新增|重写|丢弃条目|每队输入|每队输出',[[v[k]for k in ['arm','calls','new','revise','discarded','mean_input_per_team','mean_output_per_team']]for v in read('costs.csv')])
(W/'TABLES.md').write_text('\n'.join(line).replace('\u200b','')+'\n')
