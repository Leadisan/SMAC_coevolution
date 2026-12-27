"""No optimization here. Reconcile all receipts and make policy-conditional inference."""
import csv
from collections import Counter
import itertools
import math
import numpy as np
from .stage1 import DIR, compare, holm, assert_paired, read, save_json, digest, require, sha
from .dispatch import JOBS
from .replicas import STARTS,run_dir
from .study import ARMS,SIDS,decision_dir
from .seal import audit_job, audit_dev, journals

NAMES=dict(base='冻结基础库',planning='冻结库上仅规划',explore_only='自主训练后统计选配',
           full='双向协同',decoupled='自主训练后集中规划',precommit='预定 GPT 课程后集中规划',
           full_parent='双向组同分工换回父技能',full_default='双向终版库用初始分工',
           full_r1='双向第一轮产物',full_prior='双向终版库沿用末轮重排前分工',
           full_r1_latest='双向终版库用首轮分工',decoupled_parent='解耦组同分工换回父技能',
           decoupled_default='解耦终版库用初始分工',precommit_default='预定终版库用初始分工',
           precommit_parent='预定组同分工换回父技能')
SEEDS=[str(x) for x in STARTS]
MAIN='blind_300'

def cross_stats(diff):
    """Independent resampling of training seeds and openings. Signs permuted per opening."""
    x=np.asarray(diff,dtype=int)
    s,n=x.shape
    rng=np.random.default_rng(20261218)
    stats=[]
    for _ in range(100):
        seeds=rng.integers(0,s,(500,s))
        cols=rng.integers(0,n,(500,n))
        stats.extend(x[seeds[:,:,None],cols[:,None,:]].mean(axis=(1,2))*100)
    # Exact conditional two-sided sign-flip test, including ties and integer multiplicities.
    z=x.sum(axis=0)
    dist=Counter({0:1})
    for a in z:
        if a:
            new=Counter()
            for k,v in dist.items():
                new[k+int(a)]+=v
                new[k-int(a)]+=v
            dist=new
    p=sum(v for k,v in dist.items() if abs(k)>=abs(z.sum()))/sum(dist.values())
    return dict(mean_pp=round(float(100*x.mean()),5),ci95_pp=np.percentile(stats,[2.5,97.5]).round(5).tolist(),
                conditional_sign_flip_p=p,seed_net=[int(row.sum()) for row in x])

def compare_rows(a,b):
    assert_paired(a,b)
    changed=used=0
    for x,y in zip(a['episodes'],b['episodes']):
        ta,tb=x['planner_telemetry'],y['planner_telemetry']
        changed+=int(ta['actions_sha256']!=tb['actions_sha256'])
        used+=int(bool(set(ta['skill_step_counts'])&set(SIDS)))
    return dict(**compare(a['outcomes'],b['outcomes']),changed=changed,new_active=used)

def mechanisms(seed):
    rows=[]
    for r,sid in enumerate(SIDS,1):
        d=decision_dir(seed)
        state=read(d/f'full_r{r}_state.json')
        ev=read(d/f'full_r{r}_evidence.json')
        meta=state['meta'][sid]
        card=ev['paired_evidence'][sid]
        task=meta['task']
        plan=read(d/f's{seed}_full_plan{r}.json')
        tag=f's{seed}_full_plan{r}'
        if plan['adopted']:
            chosen=read(JOBS/(tag+'_exp'+plan['winner'])/'result.json')
        else:
            key='shared' if r==1 else 'full'
            chosen=read(JOBS/f's{seed}_{key}_r{r}_probe_active'/'result.json')
        active=sum(int(sid in e['planner_telemetry']['skill_step_counts']) for e in chosen['episodes'])
        rows.append(dict(round=r,task=task,unit=meta['unit'],adopted=plan['adopted'],active=active,
            joint=card['joint_deployment']['paired_vs_reference'],slot=card['learned_slot']['paired_vs_reference'],
            routing=card['role_and_timing'],confirmation=plan['confirmation'],
            deployment=plan['chosen']['plan_name'],train=state['training']))
    return rows

def physical():
    # Unique steps actually spent, including common starts and interface checks.
    by=Counter()
    incomplete=[]
    for path in DIR.rglob('*.steps'):
        from paper_coev.coev_v5.ledger_env import read_journal
        try:
            by.update(read_journal(path))
        except RuntimeError:
            incomplete.append(str(path))
    return dict(steps=dict(by),total=sum(by.values()),incomplete=incomplete)

def summarize():
    lock=read(DIR/'test_lock.json')
    require(sha(DIR/'test_lock.json')==read(DIR/'tests_complete.json')['test_lock_sha'] and
            lock['code_lock_sha']==sha(DIR/'study.sha256'),'seal mismatch')
    audit=audit_dev()
    require(digest(audit)==lock['audit_digest'],'development drift')
    checks,pairs={},{}
    for j in lock['jobs']:
        root=JOBS/j['tag']
        require(read(root/'input.json')==j,'post-seal intervention')
        checks[j['tag']]=audit_job(root,pairs)
    scores,contrasts,means={},{},{}
    with (DIR/'paired_outcomes.csv').open('w',encoding='utf8') as f:
        table=csv.writer(f)
        table.writerow(['panel','seed','arm','case_id','sc2_seed','initial_state_hash','won','ep_len','actions_sha256','new_skill_steps','source'])
        for panel,mapping in lock['index'].items():
            scores[panel]={}
            contrasts[panel]={}
            diffs={k:[] for k in ('decoupled','precommit')}
            for seed in SEEDS:
                ev={name:read(JOBS/tag/'result.json') for name,tag in mapping[seed].items()}
                a=ev['full']
                scores[panel][seed]={}
                contrasts[panel][seed]={}
                for arm,b in ev.items():
                    scores[panel][seed][arm]=dict(wins=b['wins'],n=b['n'],rate=b['wins']/b['n'])
                    if arm!='full':
                        contrasts[panel][seed][arm]=compare_rows(a,b)
                    if arm in diffs:
                        diffs[arm].append(np.asarray(a['outcomes'])-np.asarray(b['outcomes']))
                    for e in b['episodes']:
                        t=e['planner_telemetry']
                        table.writerow([panel,seed,arm,e['case_id'],e['seed'],e['initial_state_hash'],e['won'],e['ep_len'],
                            t['actions_sha256'],sum(t['skill_step_counts'].get(k,0) for k in SIDS),mapping[seed][arm]])
            means[panel]={k:cross_stats(x) for k,x in diffs.items()}
            adjusted=holm({k:v['conditional_sign_flip_p'] for k,v in means[panel].items()})
            for k,v in adjusted.items():
                means[panel][k]['holm_p']=v
    return dict(scores=scores,full_minus=contrasts,across_seeds=means,seed_mechanisms={s:mechanisms(int(s)) for s in SEEDS},
           budget=audit['budgets'],test_receipts=checks,physical=physical(),test_lock=sha(DIR/'test_lock.json'))

def fmt_ci(x):
    return f"[{x[0]:+.2f}, {x[1]:+.2f}]"

def report(data):
    scores=data['scores'][MAIN]
    paired=data['full_minus'][MAIN]
    means=data['across_seeds'][MAIN]
    primary=paired['2100']['decoupled']
    primary_positive=primary['net']>0 and primary['p']<.05
    confirm=all(v['mean_pp']>0 and v['holm_p']<.05 and min(v['seed_net'])>0 for v in means.values())
    first=scores['2100']
    verdict=('首种子支持双向组相对解耦组的正收益。' if primary_positive else
             '首种子显示双向组显著落后。' if primary['p']<.05 else '首种子未检出双向组相对解耦组的显著收益。')
    verdict+=('三个种子相对两项对照均为正，且两项条件检验通过校正。' if confirm else
             '综合三个种子，尚不足以认定持续反馈稳定优于两项对照。')
    lines=['# BiCoSkill V9 主实验结果','',f'**{verdict}**','',
        f"预注册 S2100 配对盲测中，双向协同 {first['full']['wins']}/300，解耦组 {first['decoupled']['wins']}/300。"
        f"双向组救回 {primary['saved']} 局、丢掉 {primary['lost']} 局，净增 {primary['net']:+d} 胜。"
        f"胜率差 {primary['pp']:+.2f} 个百分点，95% 配对区间 {fmt_ci(primary['paired_ci95_pp'])}，双侧精确 McNemar p={primary['p']:.5g}。",
        '', '## 同一批 300 个开局的三次训练重复','',
        '| 部署 | S2100 | S2200 | S2300 | 种子均值 |','|---|---:|---:|---:|---:|']
    for arm in ('full','decoupled','precommit','base','planning','explore_only','full_r1','full_parent',
                'full_prior','full_r1_latest','full_default','decoupled_default','decoupled_parent','precommit_default','precommit_parent'):
        w=[scores[s][arm]['wins'] for s in SEEDS]
        lines.append('| '+NAMES[arm]+' | '+' | '.join(f'{v}/300' for v in w)+f' | {sum(w)/9:.2f}% |')
    lines+=['','| 双向组相对 | 各种子净增胜局 | 平均差，百分点 | 交叉配对 95% 区间 | 条件 p | Holm p |','|---|---|---:|---|---:|---:|']
    for k,v in means.items():
        lines.append(f"| {NAMES[k]} | {v['seed_net']} | {v['mean_pp']:+.2f} | {fmt_ci(v['ci95_pp'])} | {v['conditional_sign_flip_p']:.4g} | {v['holm_p']:.4g} |")
    lines+=['','三次训练各自从独立示范和初始化开始，组内共享 45 万步基础库。同一开局在三个种子上复用。'
             '交叉区间对训练种子与开局独立重采样 5 万次，组内一直保持配对。条件检验将每个开局的三种子差值共同翻转符号，'
             '对两项比较做 Holm 校正。三个训练种子仍不足以精确估计训练随机性。首种子结果包含在均值中。','',
             '## 分开看新技能和重排的作用','',
             '| 种子 | 参照 | 救回 | 丢掉 | 净增 | 动作变化局 | 双向组调用新技能局 |',
             '|---|---|---:|---:|---:|---:|---:|']
    for s in SEEDS:
        for k in ['decoupled','precommit','full_parent','full_prior','full_r1_latest','full_r1','base']:
            c=paired[s][k]
            lines.append(f"| {s} | {NAMES[k]} | {c['saved']} | {c['lost']} | {c['net']:+d} | {c['changed']} | {c['new_active']} |")
    lines+=['','换回父技能保留当前共享权重、角色、目标和调用条件，只替换新增技能编号。该差异估计新增槽位的边际贡献。'
             '沿用旧分工的对照也保持最终权重，比较重新部署。与第一轮产物的差异还包含继续训练。'
             '解耦组的任务来源和训练搭档均可不同，预定课程组共享首轮学习任务与训练产物，后续差异仍包括训练方向和战术时机。','',
             '## 开发集中的双向反馈','',
             '| 种子 | 轮 | 训练任务 | 局部完成 / 触发 | 父技能完成 | 准入 | 同分工新槽净胜 | 重排确认救回 / 丢掉 | 采纳重排 | 采纳后新槽调用局 / 150 |',
             '|---|---|---|---:|---:|---|---:|---|---|---:|']
    for s,rows in data['seed_mechanisms'].items():
        for row in rows:
            u,c=row['unit'],row['confirmation']
            lines.append(f"| {s} | {row['round']} | {row['task']['skill_name']} | {u['success']}/{u['eligible']} | {u['parent_success']} | "
                f"{'是' if u['admitted'] else '否'} | {row['slot']['net']:+d} | {c['saved']}/{c['lost']} | {'是' if row['adopted'] else '否'} | {row['active']} |")
    lines+=['','每轮单测面板有 80 局，任务成功仅衡量首次触发后的短窗口。通过门槛表明可调用且行为有变化。'
             '须另看对父技能的配对结果才能判断学习增量。开发探索与确认面板分别复用，不能算作新盲测。','',
             '## 未参与优化的其他面板','',
             '| 面板 | 双向三种子胜局 | 解耦三种子胜局 | 预定三种子胜局 | 双向减解耦，百分点 |',
             '|---|---|---|---|---:|']
    for p,ss in data['scores'].items():
        if p==MAIN:
            continue
        lines.append('| '+p+' | '+' | '.join('、'.join(str(ss[s][k]['wins']) for s in SEEDS) for k in ARMS)+
                     f" | {data['across_seeds'][p]['decoupled']['mean_pp']:+.2f} |")
    lines+=['','每组每种子 150 局。多巨像和包围开局是分布变化，6v6 为同阵营零样本规模迁移。'
             '附加面板仅解释外推，不参与挑选。','',
             '## 预算和复核','',
             '| 种子 | 组别 | 训练步含示范 | 组内开发步 | 公共诊断步 | 请求含重试 | 有效输入 / 输出 token |',
             '|---|---|---:|---:|---:|---:|---:|']
    for s in SEEDS:
        for k in ARMS:
            d=data['budget'][s][k]
            lines.append(f"| {s} | {NAMES[k]} | {d['train']} | {d['dev_steps']} | {d['common_diagnostic_steps']} | "
                         f"{d['attempts']} | {d['input_tokens']} / {d['output_tokens']} |")
    lines+=['','每组分别计入共享计算。各组均有 5150 局开发额度、6 次有效模型请求和 9 个规划候选。'
             '局长与生成长度不同，所以实际总交互步、重试和 token 消耗有差异。公共诊断步只列三种子共同执行的基础库验证任务。'
             '预检和额外基础评估等实际物理总开销另见结果文件。','',
             '请求日志指定 gpt-6.3-astra 和 high，无其他模型回退。CLI 成功事件可能没有返回后端模型标识。'
             'LLM 冻结且只在局间生成结构化规则与任务，局内共享团队可观测信息，集中分配角色。'
             '任务在八类模板内选择，奖励权重受限。攻击可用掩码不代表武器已完成冷却。','',
             '[逐局 CSV](paired_outcomes.csv) · [统计和轨迹索引](v9_results.json) · [冻结部署](test_lock.json) · '
             '[开发复核](dev_audit.json) · [原协议](protocol.json) · [补充设计](replication_plan.md) · [详细方法](METHOD.md) · '
             '[模型请求](calls/) · [任务、权重与账本](jobs/)']
    (DIR/'V9_REPORT.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    data=summarize()
    save_json(DIR/'v9_results.json',data)
    report(data)
    print('Verified V9 report',data['across_seeds'][MAIN])
