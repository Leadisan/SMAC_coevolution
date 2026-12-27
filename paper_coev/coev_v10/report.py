"""Score only a fully sealed study. Never treat repeated seeds as independent openings."""
from collections import Counter
import csv
import itertools
from pathlib import Path
import numpy as np
from paper_coev.coev_v5.ledger_env import read_journal
from paper_coev.coev_v52b.stats import holm,compare
from paper_coev.coev_v9.report import cross_stats
from .common import DIR,STARTS,require,read,sha,digest,exact
from .panels import MAIN,TEST
from .contracts import selected
from .study import KEYS,path
from .seal import audit_dev,audit_records,result

NAMES={'full':'双向协同','precommit':'预定 GPT 课程后集中规划','full_parent':'双向同分工关闭全部新增策略',
       'precommit_parent':'预定同分工关闭全部新增策略','base':'冻结基础库','r1':'双向第一轮','r2':'双向第二轮',
       'replay':'相同任务用初始分工重训后按双向方案部署','without_r1':'仅关闭第一轮新增策略',
       'without_r2':'仅关闭第二轮新增策略','without_r3':'仅关闭第三轮新增策略'}
CO=('precommit','full_parent')
SEEDS=[str(s) for s in STARTS]

def seed_p(nets):
    dist=[abs(sum(s*n for s,n in zip(sign,nets))) for sign in itertools.product([-1,1],repeat=len(nets))]
    return sum(x>=abs(sum(nets)) for x in dist)/len(dist)

def combined(matrix):
    x=cross_stats(matrix)
    x['seed_sign_p']=seed_p(x['seed_net'])
    x['positive']=sum(t>0 for t in x['seed_net'])
    return x

def strict_contrast(a,b,key):
    v=compare(a['outcomes'],b['outcomes'])
    changes=active=inactive_diff=0
    for e,f in zip(a['episodes'],b['episodes']):
        t=e['planner_telemetry']
        changed=t['actions_sha256']!=f['planner_telemetry']['actions_sha256']
        used=any(t['skill_step_counts'].get(k,0) for k in KEYS)
        changes+=changed
        active+=used
        inactive_diff+=int(changed and not used)
    if key=='full_parent':
        require(not inactive_diff,'parent differs without invocation')
    return dict(v,changed=changes,activated=active)

def mechanism(s):
    d=path(int(s))
    pre=read(d/'precommit.json')
    info=[]
    for r,k in enumerate(KEYS,1):
        card=read(d/f'full_{k}_card.json')
        h=read(d/f'full_plan{r}.json')['history']
        task=card['task']
        c=card['card']
        w=c['unit']
        job=read(d/f'full_{k}_job.json')
        rec=result(job['training']['tag'])
        info.append(dict(r=r,task=task,pre=pre[k],admitted=c['admitted'],window=w,
              changed_task=set(task['cells'])!=set(pre[k]['cells']) or any(task[x]!=pre[k][x] for x in ['event','partners','lead_guide','helper_guide','handover','duration','target']),
              training_under_replan=job['training']['tag']!=job['shadow']['tag'],
              version=c['chosen'],training=rec['stats'],vs_parent=c['vs_parent'],vs_active=c['vs_active'],
              adopted=h['adopted'],confirm=h['confirmation'],exposure=h['assignments'],plan=h['actual_plan']))
    return info

def physical():
    by=Counter()
    problems=[]
    for j in DIR.rglob('*.steps'):
        try:by.update(read_journal(j))
        except RuntimeError:problems.append(str(j))
    return dict(by=dict(by),unreconciled=problems,total=sum(by.values()))

def summarize():
    lock=read(DIR/'test_lock.json')
    completion=read(DIR/'tests_complete.json')
    require(completion==dict(n=len(lock['jobs']),sha=sha(DIR/'test_lock.json')) and
           lock['code_sha']==sha(DIR/'study.sha256') and lock['dev_sha']==sha(DIR/'dev_audit.json'),'seal')
    audit=audit_dev()
    require(digest(audit)==digest(read(DIR/'dev_audit.json')),'development changed')
    tests=audit_records(lock['jobs'],set())
    stats={}
    domains={}
    with (DIR/'paired.csv').open('w',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow(['panel','seed','arm','case','sc2_seed','hash','won','length','actions','wide','giant','r1','r2','r3','job'])
        for panel in TEST:
            counts,paired={},{}
            matrices={k:[] for k in (('precommit','full_parent','replay','base','r1') if panel==MAIN else CO)}
            for s in SEEDS:
                mapping=lock['index'][panel][s]
                data={arm:result(tag) for arm,tag in mapping.items()}
                full=data['full']
                counts[s]={}
                paired[s]={}
                for arm,b in data.items():
                    counts[s][arm]=b['wins']
                    if arm!='full':paired[s][arm]=strict_contrast(full,b,arm)
                    if arm in matrices:matrices[arm].append(np.array(full['outcomes'])-np.array(b['outcomes']))
                    for ep in b['episodes']:
                        t=ep['planner_telemetry']
                        steps=[t['skill_step_counts'].get(k,0) for k in KEYS]
                        w.writerow([panel,s,arm,ep['case_id'],ep['seed'],ep['initial_state_hash'],ep['won'],ep['ep_len'],
                              t['actions_sha256'],int(t['wide']),int(t['giant']),*steps,mapping[arm]])
                        if panel==MAIN:
                            name=('wide' if t['wide'] else 'tight')+('_giant' if t['giant'] else '_no_giant')
                            c=domains.setdefault(name,{}).setdefault(arm,Counter())
                            c['n']+=1
                            c['won']+=ep['won']
                            c['active']+=int(sum(steps)>0)
            summary={k:combined(matrix) for k,matrix in matrices.items()}
            corrected=holm({k:summary[k]['conditional_sign_flip_p'] for k in CO})
            for k in CO:summary[k]['holm_p']=corrected[k]
            stats[panel]=dict(scores=counts,paired=paired,combined=summary,n=full['n'])
    m={s:mechanism(s) for s in SEEDS}
    complete=[s for s,rows in m.items() if any(rows[i]['adopted'] and rows[i]['exposure'][KEYS[i]]>0 and
                  rows[i+1]['training_under_replan'] and rows[i+1]['changed_task'] and
                  rows[i+1]['training'].get('retained_'+KEYS[i],0)>0 for i in (0,1))]
    g=stats[MAIN]['combined']
    evidence=all(g[k]['ci95_pp'][0]>0 and g[k]['positive']>=6 and g[k]['holm_p']<.05 for k in CO)
    return dict(panels=stats,co_primary=evidence,complete_loop=complete,mechanisms=m,domains=domains,
             budgets=audit['costs'],calls=len(audit['calls']),unreported_model=sum(not a['reported'] for a in audit['calls'].values()),
             attempts=sum(a['attempts'] for a in audit['calls'].values()),tests=tests,physical=physical(),lock=completion['sha'])

def report(data):
    m=data['panels'][MAIN]
    yes=data['co_primary'] and len(data['complete_loop'])>=2
    verdict='本批数据支持多轮双向协同及新增执行能力的正收益。' if yes else '本批数据未满足双向协同与新增执行能力同时稳定获益的判据。'
    lines=['# BiCoSkill V10 主实验','',f'**{verdict}**','',
          '神族 5v5，难度 7。每个训练种子在同一组 600 个新开局上逐局配对。数字为胜局数。','',
          '| 部署 | '+' | '.join(SEEDS)+' | 平均胜率 |','|---|'+'---:|'*9]
    for k,name in NAMES.items():
        wins=[m['scores'][s][k] for s in SEEDS]
        lines.append('| '+name+' | '+' | '.join(map(str,wins))+f' | {sum(wins)/48:.2f}% |')
    lines+=['','## 双向协同减去相应对照','',
        '| 对照 | 逐种子净胜 | 平均差，百分点 | 交叉配对 95% 区间 | 开局置换 p | Holm p | 训练种子置换 p |',
        '|---|---|---:|---|---:|---:|---:|']
    for k,v in m['combined'].items():
        adj=f"{v['holm_p']:.5g}" if k in CO else '诊断'
        lines.append(f"| {NAMES[k]} | {v['seed_net']} | {v['mean_pp']:+.2f} | [{v['ci95_pp'][0]:+.2f}, {v['ci95_pp'][1]:+.2f}] | {v['conditional_sign_flip_p']:.5g} | {adj} | {v['seed_sign_p']:.5g} |")
    lines+=['','主比较为预定课程与同分工父执行器。交叉区间同时重采样训练种子和开局。开局置换检验以本批训练产物为条件，同一开局的八条记录一起翻转符号。训练种子置换检验按八组训练结果翻转，仅作敏感性分析。','',
         '## 新增执行能力是否真的改变胜负','',
         '| 种子 | 调用局 | 动作改变局 | 相对父技能救回 / 丢掉 | 相对预定课程救回 / 丢掉 |',
         '|---|---:|---:|---:|---:|']
    for s in SEEDS:
        a,b=[m['paired'][s][k] for k in ('full_parent','precommit')]
        lines.append(f"| {s} | {a['activated']} | {a['changed']} | {a['saved']} / {a['lost']} | {b['saved']} / {b['lost']} |")
    lines+=['','关闭新增网络时保留角色、目标、绑定、交接和原有控制器。固定任务的重训对照保留双向组提出的任务、奖励、版本时点和最终部署，改变训练时的背景分工。其差异不能单独代表语言模型的贡献。','',
        '## 反馈与下一轮探索','',f"出现新增策略经重排实际上场、下一轮按新分工训练且任务结构有别于预定课程的种子共 {len(data['complete_loop'])} 个，记录为 {data['complete_loop']}。这是过程证据。",'',
        '| 种子 | 轮 | 触发事件 | 预定事件 | 专项首窗变化 / 触发 | 任务分差 | 入库 | 开发同角色净胜 | 重排采纳 | 本轮新增调用局 / 192 |',
        '|---|---:|---|---|---:|---:|---|---:|---|---:|']
    for s,rows in data['mechanisms'].items():
        for v in rows:
            w=v['window']
            lines.append(f"| {s} | {v['r']} | {v['task']['event']} | {v['pre']['event']} | {w['changed']} / {w['n']} | {w['means'].get('score',0):+.4f} | {'是' if v['admitted'] else '否'} | {v['vs_parent']['net']:+d} | {'是' if v['adopted'] else '否'} | {v['exposure']['r'+str(v['r'])]} |")
    lines+=['','## 历史规则提示的开局域','',
        '| 开局 | 每组种子与开局组合数 | 双向 | 预定 | 同分工父执行器 |','|---|---:|---:|---:|---:|']
    for name,v in sorted(data['domains'].items()):
        lines.append(f"| {name} | {v['full']['n']} | "+' | '.join(str(v[k]['won']) for k in ('full',*CO))+' |')
    lines+=['','wide 表示开局直径大于 6，giant 表示友方有巨像。各子域为描述性分组。旧规则的 2,000 局只用于先验，它使用过当前智能体看不到的冷却信息。','',
         '## 其他独立评估','', '| 面板 | 每组每种子局数 | 双向 | 预定 | 同分工父执行器 |','|---|---:|---:|---:|---:|']
    for p,v in data['panels'].items():
        if p==MAIN:continue
        lines.append(f"| {p} | {v['n']} | "+' | '.join(f"{sum(b[k] for b in v['scores'].values())/(8*v['n']):.2%}" for k in ('full',*CO))+' |')
    lines+=['','## 资源与证据范围','',
         f"每组每种子含示范 100 万训练步，7,104 局组内开发额度，另有共享初始诊断 192 局。6 次有效决策，实际局长和 token 不同。共 {data['calls']} 次有效结构化响应，含重试 {data['attempts']} 次请求。指定 gpt-6.3-astra high，{data['unreported_model']} 次未由 CLI 独立报告后端型号。局内没有模型调用。",
         '',f"封存后独立执行 {len(data['tests'])} 项任务，共 {sum(x['n'] for x in data['tests'].values())} 局。内容相同的部署只实际计费一次。所有账本共 {data['physical']['total']} 步，未完整账本数 {len(data['physical']['unreconciled'])}。详见完整结果中的预算与核对项。",
         '', '[方法](METHOD.md) · [逐局记录](paired.csv) · [完整结果](results.json) · [开发核查](dev_audit.json) · [冻结测试](test_lock.json) · [历史核对](historical.json)']
    (DIR/'V10_REPORT.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    data=summarize()
    exact(DIR/'results.json',data)
    report(data)
    print('VERIFIED',data['co_primary'],data['complete_loop'],data['panels'][MAIN]['combined'],flush=True)
