"""Independent arithmetic audit and skill-level report, after the frozen run.

Does not import Task/reward implementation. Does not start or control SC2.
"""
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

ROOT=Path('/home/ubuntu/yunpan/RSI-STAR')
OUT=ROOT/'paper_coev/runs/llm_goal_regroup_20261210_v2'


def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x): Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')


def main():
    summary=read(OUT/'summary.json')
    protocol=read(OUT/'protocol.json')
    contract=read(OUT/'task_contract.json')
    assert summary['status']=='complete'
    assert sha(ROOT/'paper_coev/diagnostics/goal_regroup_20261210.py')==protocol['source_sha256']
    assert sha(OUT/'task_contract.json')==protocol['contract_sha256']
    assert all(sha(ROOT/p)==h for p,h in protocol['additional_source_hashes'].items())
    assert not summary['protected_source_changes']
    assert all(sha(ROOT/p)==h for p,h in protocol['protected_source_hashes'].items())
    assert all(sha(ROOT/p)==h for p,h in contract['reference_files'].items())
    provenance=read(OUT/'reference_provenance.json')
    assert sha(ROOT/provenance['manifest'])==provenance['manifest_sha256']
    teacher_manifest=read(ROOT/provenance['manifest'])
    assert all(sha(ROOT/p)==h for p,h in teacher_manifest['sources'].items())
    evaluations={k:read(OUT/'evals'/f'{k}.json') for k in ('initial','dense_goal','sparse_goal')}
    trace_checks={}
    for name,res in evaluations.items():
        last={}; streak={}; goals={}; terminals={}; steps=0; maxerr=0.
        behavior=Counter(); outside_distance_change=[]
        with gzip.open(OUT/'evals'/f'{name}.jsonl.gz','rt') as f:
            for line in f:
                row=json.loads(line); key=row['case_id']
                pre=np.asarray(row['obs_before']); post=np.asarray(row['obs_after'])
                mask=np.asarray(row['avail_before']); actions=np.asarray(row['actions'])
                assert np.all(mask[np.arange(5),actions]>.5)
                if key not in goals:
                    goals[key]=np.clip((pre[:,87:89]*32).mean(0),[3,4],[8,28])
                    streak[key]=0
                    assert row['step']==1
                else:
                    assert np.array_equal(pre,last[key])
                goal=goals[key]
                assert np.max(np.abs(goal-np.asarray(row['task']['goal'])))<1e-6
                def metrics(o):
                    alive=o[:,85]>0
                    ds=np.linalg.norm(o[:,87:89]*32-goal,axis=1)
                    ds[~alive]=32
                    return int(alive.sum()),float(o[:,85:87].mean()),ds
                n0,h0,d0=metrics(pre); n,h,d=metrics(post)
                for j,action in enumerate(actions):
                    if pre[j,85]<=0: continue
                    zone='inside' if d0[j]<=3.5 else 'outside'
                    behavior[zone+'_steps']+=1
                    behavior[zone+'_move_commands']+=int(2<=action<=5)
                    behavior[zone+'_stop_commands']+=int(action==1)
                    behavior[zone+'_attack_commands']+=int(action>=6)
                    if zone=='outside' and post[j,85]>0:
                        outside_distance_change.append(float(d0[j]-d[j]))
                eligible=n==5 and h>=.85
                streak[key]=streak[key]+1 if eligible and d.max()<=3.5 else 0
                success=streak[key]>=2
                failed=(not success) and ((not eligible) or row['native_done'] or row['step']>=24)
                # Evaluations always log this common dense task score, regardless of training arm.
                expected=4*(np.maximum(d0-3.5,0).mean()-np.maximum(d-3.5,0).mean())/16
                expected-=4*max(0,h0-h)+.01
                expected+=2*success-1*failed
                err=abs(expected-row['task_reward']); maxerr=max(maxerr,err)
                assert err<1e-6
                assert row['task']['skill_success']==success
                assert abs(row['task']['health']-h)<1e-7
                assert abs(row['task']['max_distance']-float(d.max()))<1e-6
                if success or failed:
                    assert key not in terminals
                    terminals[key]=(success,row['step'])
                else: assert key not in terminals
                last[key]=post; steps+=1
        assert len(terminals)==48
        assert sum(x[0] for x in terminals.values())==res['skill_successes']
        for r in res['episodes']:
            assert terminals[r['case_id']]==(r['skill_success'],r['skill_steps'])
        assert sha(OUT/'evals'/f'{name}.jsonl.gz')==res['trace_sha256']
        assert sha(res['checkpoint'])==res['checkpoint_sha256']
        trace_checks[name]=dict(steps=steps,completed_tasks=48,reward_max_error=maxerr,
                               illegal_actions=0,termination_recomputed=True,observation_chains_verified=True,
                               behavior_counts=dict(behavior),
                               mean_outside_distance_progress=float(np.mean(outside_distance_change)),
                               interpretation='Command counts are not firing or damage; this is descriptive trajectory evidence only.')
    keys=list(evaluations)
    pairing={}
    for i,a in enumerate(keys):
        for b in keys[i+1:]:
            ea,eb=evaluations[a]['episodes'],evaluations[b]['episodes']
            assert len(ea)==len(eb)==48
            assert all(all(x[k]==y[k] for k in ('case_id','seed','initial_state_hash')) for x,y in zip(ea,eb))
            pairing[a+'__'+b]=48
    dense=evaluations['dense_goal']
    # Verify the deployable option produces the frozen evaluation actions and
    # hands control back on the same transition, without an environment reset.
    import torch
    from paper_coev.diagnostics.regroup_option_20261210 import RegroupOption
    torch.set_num_threads(1)
    option=RegroupOption(dense['checkpoint'],OUT/'task_contract.json')
    grouped={}
    with gzip.open(OUT/'evals/dense_goal.jsonl.gz','rt') as f:
        for line in f:
            row=json.loads(line);grouped.setdefault(row['case_id'],[]).append(row)
    adapter_steps=0
    for rows in grouped.values():
        first=rows[0]
        option.start(np.asarray(first['obs_before'],np.float32),np.asarray(first['avail_before'],np.float32))
        for i,row in enumerate(rows):
            actions=option.act(np.asarray(row['obs_before'],np.float32),np.asarray(row['avail_before'],np.float32))
            assert np.array_equal(actions,row['actions'])
            status=option.observe_result(np.asarray(row['obs_after'],np.float32),row['native_done'])
            assert status['done']==(i==len(rows)-1)
            assert status['metrics']['skill_success']==row['task']['skill_success']
            adapter_steps+=1
        assert option.task is None
    def aggregate(rr):
        return dict(n=len(rr),successes=sum(r['skill_success'] for r in rr),
                    mean_health=float(np.mean([r['health'] for r in rr])),
                    mean_steps=float(np.mean([r['skill_steps'] for r in rr])),
                    failures=dict(Counter(r['reason'] for r in rr if not r['skill_success'])))
    buckets={}
    for r in dense['episodes']:
        distance=r['initial']['max_distance']
        key='initial_max_distance_under_12' if distance<12 else 'initial_max_distance_12_plus'
        buckets.setdefault(key,[]).append(r)
    training={}
    initial_weights=torch.load(OUT/'initial.pt',map_location='cpu',weights_only=False)['state_dict']
    for arm in ('dense_goal','sparse_goal'):
        t=read(OUT/arm/'skill_training.json')
        assert t['steps']==32768 and t['illegal_actions']==0
        trainlog=read(OUT/arm/'train_log.json')
        assert trainlog['meta']['env_steps_trained']==32768
        training[arm]=dict(steps=t['steps'],completed_tasks=len(t['episodes']),
            successes=sum(r['skill_success'] for r in t['episodes']),
            native_reward_ignored=t['native_reward_ignored'],
            actual_initial_min_health=min(r['initial']['health'] for r in t['episodes']),
            actual_initial_min_max_distance=min(r['initial']['max_distance'] for r in t['episodes']),
            placement_note='Requested spawn geometry is filtered at distance>=7; native placement can shift units. Goals and rewards use actual observed coordinates, and no recorded training task begins inside the success radius.')
        assert training[arm]['actual_initial_min_health']>=.999
        assert training[arm]['actual_initial_min_max_distance']>3.5
        weights=torch.load(OUT/arm/'model_final.pt',map_location='cpu',weights_only=False)['state_dict']
        assert all(torch.isfinite(v).all().item() for v in weights.values())
        changed=[k for k,v in weights.items() if k.startswith('actor') and not torch.equal(v,initial_weights[k])]
        assert changed
        training[arm].update(actor_tensors_changed=len(changed),all_weights_finite=True)
        # A separate log uses task semantics without altering the production logger.
        write(OUT/arm/'skill_learning_curve.json',[
            dict(env_steps=h['env_steps'],recent_skill_success_rate=h['train_win_rate'],
                 mean_task_return=h['train_return'],entropy=h['entropy']) for h in trainlog['history']])
    primary={
        'dense_vs_initial':summary['paired_skill_success']['initial__dense_goal'],
        'dense_vs_sparse':summary['paired_skill_success']['dense_goal__sparse_goal']}
    ordered=sorted(primary,key=lambda k:primary[k]['p_value'])
    holm={}; running=0
    for i,k in enumerate(ordered):
        running=max(running,min(1.,(2-i)*primary[k]['p_value']));holm[k]=running
    card=dict(schema='measured-skill-capability-v1',skill='low_damage_regroup',
        task_contract=str(OUT/'task_contract.json'),checkpoint=dense['checkpoint'],
        checkpoint_sha256=dense['checkpoint_sha256'],metric='skill success, not battle win',
        scope=contract['scope'],measured=aggregate(dense['episodes']),
        by_initial_spread={k:aggregate(v) for k,v in buckets.items()},
        invocation='Bind goal from public allied positions, reset GRU and last action, append goal message, call learned actor each step; Task termination returns control to upper without resetting the game.',
        upper_status='No upper planner integration or whole-game coevolution test in this experiment.',
        provenance='Goal abstracted by Codex from historical FrozenG training behavior; policy trained from random initialization by PPO, without teacher actions.',
        limitations=['one training seed','diagnostic holdout only','official custom-unit environment differs from historical native-unit teacher','fixed task and goal-binding distribution; arbitrary new goal locations untested'],
        qd_status='Not a QD search; future candidates should be scored by this task success and cost, with descriptors such as completion time and health cost.')
    write(OUT/'capability_card.json',card)
    audit=dict(status='passed',trace_checks=trace_checks,paired_initial_hashes=pairing,
               protected_changes=[],reference_changes=[],training=training,primary_holm_p=holm,
               frozen_teacher_sources_verified=len(teacher_manifest['sources']),
               callable_option=dict(invocations=len(grouped),matching_action_vectors=adapter_steps,
                   matching_primitive_actions=5*adapter_steps,
                   identical_handover=True,environment_resets=0,
                   source_sha256=sha(ROOT/'paper_coev/diagnostics/regroup_option_20261210.py')),
               semantics='Finite-horizon skill tasks; native reward coefficient zero; no full-battle win claim.')
    write(OUT/'audit.json',audit)
    lines=['LLM 目标引导的集结技能：独立 PPO 实测','',
        '本轮将旧高胜率规则作为行为参考，由本会话 Codex 提炼技能目标和奖励，随后用 PPO 从随机权重学习动作。没有复制规则控制器，也没有使用其动作做 BC。目标来源如实保留；没有额外调用外部模型。','',
        '**目标与上层的关系。** 上层指定集合点；底层在 24 步内将五个单位带入半径 3.5 的区域、连续保持两步、全员存活且平均归一化血量与护盾不低于 85%。成功、损失过大或超时即交还控制权。整局胜率是之后上层组合的评价，本轮不计算它。','',
        '**实际结果（同一 48 个独立开局，确定性执行）。**','',
        '| 策略 | 技能完成 | 完成率 | 完成率 Wilson 95% CI | 终止平均距目标 | 平均血量/护盾 | 成功时平均步数 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for k,label in [('initial','随机初始化，未训练'),('dense_goal','PPO：目标进度奖励'),('sparse_goal','PPO：无进度奖励对照')]:
        r=evaluations[k]; dur=r['successful_mean_steps']; dur='—' if dur is None else f'{dur:.1f}'
        lines.append(f'| {label} | {r["skill_successes"]}/48 | {r["skill_success_rate"]:.1%} | {r["ci95"][0]:.1%}–{r["ci95"][1]:.1%} | {r["mean_distance"]:.2f} | {r["mean_health"]:.1%} | {dur} |')
    lines += ['',
        f'目标奖励相对训练前：{primary["dense_vs_initial"]["net"]:+d} 次完成，配对双侧原始 p={primary["dense_vs_initial"]["p_value"]:.5g}，两项 Holm 校正 p={holm["dense_vs_initial"]:.5g}。',
        f'目标奖励相对无进度奖励对照：{dense["skill_successes"]-evaluations["sparse_goal"]["skill_successes"]:+d} 次完成，原始 p={primary["dense_vs_sparse"]["p_value"]:.5g}，Holm 校正 p={holm["dense_vs_sparse"]:.5g}。', '',
        '正式两组各 32,768 个原生环境交互步，全部发生在技能任务中；共享随机初始权重、训练 seed、环境分布和 PPO 参数，使用固定最后 checkpoint。正式实验共 65,536 训练步、144 次技能评估。一个训练 seed 的配对结果不能替代多 seed 稳定性证据。','',
        '另有一次已中断的前置运行：旧 SMAC 以整局完成计数判断首次启动，技能提前结束会反复启动 SC2。前置运行完成 48 次初始策略评估；核对日志后，未完成训练交互的上界为 512 步，精确步数未保存，未纳入正式结果。修复限于独立 worker，正式任务/奖励/优化参数不变；5 步原生重置冒烟确认同一进程可反复重置，严格重置初态相同。前置记录完整保留在相邻 v1 目录的 [attempt_status.json](../llm_goal_regroup_20261210/attempt_status.json)。','',
        '**奖励。** `r = 4*(D_prev-D_next) - 4*max(0,H_prev-H_next) - 0.01 + 2*success - 1*failure`。D 为五个单位到集合区之外的平均剩余距离除以 16；H 为五个单位的归一化血量、护盾均值。死亡单位保留在分母中，不能通过牺牲掉队者满足目标。对照只去掉距离进度项。原生伤害、击杀、胜利奖励系数均为 0。','',
        '这是自定义技能目标奖励，不声称保留整局原生奖励的最优策略。任务截止是目标定义中的失败终止，bootstrap=0；下一任务 reset 后清空循环状态。生产 learner 日志中的 `train_win_rate` 在本实验仅为技能完成率的兼容字段；各臂另存 `skill_learning_curve.json`，避免误读为整局胜率。','',
        '**旧规则提供了什么。** 读取历史训练集的 200 条轨迹，只使用位置、血量、阶段及 seed/长度。困难组 100 条轨迹中，转入战斗时间中位数 12 步，队伍最大离心半径中位数由 12.70 降至 3.49。由此提出低战损集结目标；本实验的具体阈值是预先冻结的新设计，不是从测试结果反调，也不等于完整恢复旧规则。历史原生单位与当前官方自定义单位不同，旧 90% 胜率不在此迁移或复现。','',
        '冻结后的额外参考核查显示，旧困难训练轨迹只有 8/100 满足本次这个指定集合点、全员、连续两步的具体合同。旧策略会选择其他集结位置或更早接战，因此本任务是受旧行为启发的新目标，不是旧高胜率战术的等价重现。这个目标能否帮助上层赢，仍需独立检验；没有据此改动阈值或训练条件。见 [参考任务差异核查](reference_task_check.json)。','',
        '**下层反馈上层的知识。** 见能力卡中的目标完成概率、初始离散程度分桶、完成时间、血量代价与失败原因。它使上层知道这个技能在什么条件下值得调用，而不是只返回“梯度更新正常”。上层调用时仅在任务终止后接回当前游戏状态；训练中的重置不是部署动作。','',
        '**边界。** 这是一个已测局部技能候选，没有完成上层调用对照、全局协同演化或 QD 搜索。集合点由公开己方位置生成；任意新目标位置、战斗中触发和其他种族尚未验证。不能将技能完成率称作对局胜率，亦不能由此承诺主算法 90%。','',
        '**核查。** 全部 3 组两两比较的初态哈希均 48/48 一致；逐步独立重算技能奖励、终止条件和观测连续性，动作合法；被冻结的生产代码、锁文件和参考轨迹未变。','',
        '- [可执行任务合同](task_contract.json)',
        '- [能力卡](capability_card.json)',
        '- [可调用的技能适配器](../../diagnostics/regroup_option_20261210.py)：已用正式轨迹逐动作复核，尚未接入上层整局实验。',
        '- [独立审计](audit.json)、[汇总结果](summary.json)',
        '- [参考行为证据](reference_evidence.json)、[冻结协议](protocol.json)',
        '- [原高胜率规则与轨迹来源](reference_provenance.json)',
        '- [训练退出资源回执](resource_receipt.json)、[最终主机与 GPU 收尾检查](final_resource_receipt.json)',
        '- [上一次整局诊断的范围更正](../lower_learning_diagnostic_20261210/REPORT.md)', '']
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps(dict(audit='passed',evaluations={k:v['skill_successes'] for k,v in evaluations.items()},holm=holm)))


if __name__=='__main__': main()
