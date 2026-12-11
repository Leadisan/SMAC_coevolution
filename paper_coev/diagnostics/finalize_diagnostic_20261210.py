"""Independent arithmetic, pairing, source-integrity and candidate-archive audit."""
import csv
import itertools
import json
from pathlib import Path
import torch
from paper_coev.diagnostics.lower_learning_20261210 import ROOT, OUT, sha
from paper_coev.protocol import paired_stats, save_json
from paper_coev.qd_archive import BehaviorGridArchive


ARMS = ['ppo_original','ppo_unsoftened','ppo_unsoftened_potential']
LABELS = {'bc_greedy':'BC，确定性', 's0_greedy':'L15 S0，确定性（143,472 步参考）',
          'bc_stochastic':'BC，当前软化分布随机执行',
          'bc_unsoftened_stochastic':'BC，恢复原分布随机执行',
          'ppo_original':'原设置 PPO', 'ppo_unsoftened':'恢复 BC 原分布 + PPO',
          'ppo_unsoftened_potential':'恢复原分布 + PPO + 生存势函数'}


def main():
    summary = json.loads((OUT/'summary.json').read_text())
    middle = json.loads((OUT/'midpoint_summary.json').read_text())
    protocol = json.loads((OUT/'protocol.json').read_text())
    assert summary['status'] == middle['status'] == 'complete'
    names = ['bc_greedy','s0_greedy','bc_stochastic','bc_unsoftened_stochastic'] + [a+'_greedy' for a in ARMS] + [a+'_midpoint_greedy' for a in ARMS]
    evaluations = {n:json.loads((OUT/'evals'/f'{n}.json').read_text()) for n in names}
    for n,r in evaluations.items():
        assert r['n'] == len(r['episodes']) == 48
        assert r['wins'] == sum(e['won'] for e in r['episodes']) == sum(r['outcomes'])
        assert r['action_audit']['illegal_actions'] == 0
        assert sha(r['checkpoint']) == r['checkpoint_sha256']
        assert all(e['strict_restart'] for e in r['episodes'])
    pairs = {f'{a}__{b}':paired_stats(evaluations[a], evaluations[b]) for a,b in itertools.combinations(names,2)}
    primary = [dict(a=ARMS[0]+'_greedy', b=ARMS[1]+'_greedy'), dict(a=ARMS[1]+'_greedy', b=ARMS[2]+'_greedy')]
    for p in primary:
        p.update(paired_stats(evaluations[p['a']], evaluations[p['b']]))
    prior = 0.
    for rank,p in enumerate(sorted(primary, key=lambda x:x['p_value'])):
        prior = max(prior, min(1., (len(primary)-rank)*p['p_value']))
        p['holm_p'] = prior
    source_changes = [p for p,h in protocol['source_hashes'].items() if sha(ROOT/p) != h]
    snapshot = json.loads((OUT/'environment_snapshot.json').read_text())
    source_changes += [p for p,h in snapshot['diagnostic_sources'].items() if sha(ROOT/p) != h]
    assert not source_changes, source_changes
    # Exactly one buffer changed before the unsoftened arm; no extra BC fitting.
    bc = torch.load(ROOT/'paper_coev/runs/v2_protoss_400k_s101/shared_llm_prior_bc/model_final.pt', map_location='cpu', weights_only=False)
    raw = torch.load(OUT/'bc_unsoftened.pt', map_location='cpu', weights_only=False)
    changed = [k for k,v in bc['state_dict'].items() if not torch.equal(v, raw['state_dict'][k])]
    assert changed == ['actor_logit_scale'], changed
    training = {a:json.loads((OUT/a/'train_log.json').read_text()) for a in ARMS}
    for a,t in training.items():
        assert t['meta']['env_steps_trained'] == 49152
        assert t['meta']['seed'] == 610101
    archive = BehaviorGridArchive()
    for a in ARMS:
        r = evaluations[a+'_greedy']
        archive.add_skill(a, r, r['checkpoint'], training[a]['meta'])
    qd = archive.compute_qd_metrics()
    potential = json.loads((OUT/ARMS[2]/'potential_audit.json').read_text())
    routing = json.loads((OUT/'routing_probe.json').read_text())
    assert potential['steps'] == 49152 and potential['episodes'] > 0
    assert potential['max_discounted_identity_error'] < 1e-8
    save_json(OUT/'candidate_archive_audit.json', dict(scope='same-budget PPO candidates; not an iterative QD search', metrics=qd))
    deployed=['bc_greedy','s0_greedy']+[a+'_greedy' for a in ARMS]
    cases=[]
    for i,episode in enumerate(evaluations['bc_greedy']['episodes']):
        outcomes={n:bool(evaluations[n]['episodes'][i]['won']) for n in deployed}
        cases.append(dict(case_id=episode['case_id'], public_opening=episode['opening_regime'],
                          regime_4=episode['regime_4'], outcomes=outcomes,
                          all_failed=not any(outcomes.values())))
    save_json(OUT/'failure_targets.json', dict(
        purpose='Diagnostic counterexamples for future skills; not a learned skill or a deployable oracle router',
        restrictions='case_id is a lookup key only, never a policy input. No hidden enemy geometry is supplied. Train new seeds and confirm on new openings.',
        cases=cases, all_failed_count=sum(x['all_failed'] for x in cases)))
    curve = []
    for a in ARMS:
        for step,tag in [(0,'bc_greedy'),(24576,a+'_midpoint_greedy'),(49152,a+'_greedy')]:
            r=evaluations[tag]
            curve.append(dict(arm=a,env_steps=step,wins=r['wins'],n=r['n'],win_rate=r['win_rate'],ci_low=r['ci95'][0],ci_high=r['ci95'][1]))
    with (OUT/'learning_curve.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(curve[0])); w.writeheader(); w.writerows(curve)
    audit = dict(status='passed', evaluation_games=sum(r['n'] for r in evaluations.values()),
                 training_env_steps=sum(t['meta']['env_steps_trained'] for t in training.values()),
                 paired_comparisons=len(pairs), paired_cases_per_comparison=48, pairs=pairs,
                 primary_comparisons=primary, source_changes=source_changes,
                 initialization_changed_keys=changed, potential_audit=potential,
                 candidate_archive_metrics=qd, learning_curve=curve,
                 offline_routing_probe={k:routing[k] for k in ['scope','n','cross_validated_regime_router_wins','cross_validated_global_selection_wins']})
    save_json(OUT/'result_audit.json', audit)

    lines = ['底层 PPO / QD 实测诊断（2026-12-10）', '',
      '**任务范围更正：本轮测量整局策略的采样与 PPO 更新，不能回答独立技能是否学会。用户要求 LLM 给出技能目标、奖励、终止条件，由 PPO／QD 学习实现。技能级验收应先看目标达成、耗时和代价，再在上层组合后评价整局胜率。新任务见 [目标技能协议](../llm_goal_regroup_20261210_v2/task_contract.json)。**', '',
      '**后续技能实测已完成：** 从随机权重训练低战损集结，目标进度奖励 PPO 完成 39/48（81.25%）；训练前与无进度奖励等预算对照均 0/48。这是技能完成率，详见 [新技能报告](../llm_goal_regroup_20261210_v2/REPORT.md)。', '',
      '**本轮完成真实 SC2 训练与评估；没有验证到稳定 90% 胜率。**', '',
      f"新增训练 {audit['training_env_steps']:,} 环境步，3 支各 49,152 步；共 {audit['evaluation_games']} 局评估。"
      '所有评估使用同一个新生成的 48 开局诊断面板，与 L15 dev/test 的 case seed 不重叠。一个训练种子，CPU 推理/训练，最多 12 个 SC2，无外部模型 API。', '',
      '训练共用既有 BC（其示范预算为 16,524 步）。L15 S0 只作较大训练预算参考；不作为等预算新训练臂。'
      '面板用于诊断，不作为论文最终测试集；不能用这 48 局对未来反复选模型后再报告无偏测试性能。', '',
      '**先看采样分布。**', '',
      '| 权重与执行方式 | 胜局 | 胜率 | Wilson 95% 区间 | 实际首选动作比例 |',
      '|---|---:|---:|---|---:|']
    for n in names[:4]:
        r=evaluations[n];lo,hi=r['ci95']
        lines.append(f"| {LABELS[n]} | {r['wins']}/48 | {r['win_rate']:.1%} | {lo:.1%}–{hi:.1%} | {r['action_audit']['executed_greedy_fraction']:.1%} |")
    sample_pair=paired_stats(evaluations['bc_stochastic'], evaluations['bc_unsoftened_stochastic'])
    lines += ['',f"恢复分布相对当前随机执行：救回 {sample_pair['saved']}、丢失 {sample_pair['lost']}，净差 {sample_pair['net']:+d}，精确双侧 p={sample_pair['p_value']:.6g}。"
      '只修改 `actor_logit_scale: 0.243712 → 1`，没有训练权重。正数缩放保持 greedy 策略不变；随机评估只有一个采样种子。', '',
      '**再看实际学习曲线，全部是确定性执行。**', '',
      '| 等预算训练臂 | 0 步 | 24,576 步 | 49,152 步 | 终点对 BC：救 / 丢 / 净 / p |',
      '|---|---:|---:|---:|---|']
    for a in ARMS:
        mid=evaluations[a+'_midpoint_greedy'];r=evaluations[a+'_greedy'];p=paired_stats(evaluations['bc_greedy'],r)
        lines.append(f"| {LABELS[a]} | {evaluations['bc_greedy']['wins']}/48 | {mid['wins']}/48 | {r['wins']}/48 ({r['win_rate']:.1%}) | {p['saved']} / {p['lost']} / {p['net']:+d} / {p['p_value']:.4g} |")
    lines += ['', '半程 checkpoint 按共同步数选择，没有挑选各臂的最佳 checkpoint。表中 p 是同一权重下的逐局配对比较，不能代替多个训练 seed 的稳定性证据。', '',
      '| 预先指定的训练对照（后者减前者） | 救 / 丢 | 净胜局 | 原始 p | 两项 Holm 校正 p |',
      '|---|---:|---:|---:|---:|']
    for p in primary:
        lines.append(f"| {LABELS[p['a'].removesuffix('_greedy')]} → {LABELS[p['b'].removesuffix('_greedy')]} | {p['saved']} / {p['lost']} | {p['net']:+d} | {p['p_value']:.4g} | {p['holm_p']:.4g} |")
    lines += ['', '| 开局分桶 | BC | 原设置 PPO | 恢复分布 PPO | 恢复分布 + 势函数 |',
              '|---|---:|---:|---:|---:|']
    for bucket in sorted(evaluations['bc_greedy']['by_regime']):
        cells=[]
        for name in ['bc_greedy']+[a+'_greedy' for a in ARMS]:
            b=evaluations[name]['by_regime'][bucket]
            cells.append(f"{b['wins']}/{b['n']}")
        lines.append('| '+bucket+' | '+' | '.join(cells)+' |')
    lines += ['', '分桶用于定位后续诊断方向；样本很小，且没有逐步轨迹机制审计，不能据此断言某臂已经学会风筝、集火或保护巨像。']
    lines += ['', '**奖励与互补性。**', '',
      '`r = r_native + 0.99*Phi(next) - Phi(now)`，`Phi=2*mean(己方自身 health/shield)`，终局 Phi=0；不读取敌方全局真值。'
      f"在 {potential['episodes']} 个完整训练局上，折扣求和恒等式的最大误差为 {potential['max_discounted_identity_error']:.3g}。"
      '完整定义、价值初始化限制与后续设计见 [DESIGN_NOTES.md](DESIGN_NOTES.md)。', '',
      f"三个等预算候选占据 {qd['n_occupied_cells']}/{qd['n_total_cells']} 个格子；最强单技能 {qd['best_skill_wr']:.1%}，"
      f"固定整局选择的事后胜局并集 {qd['oracle_union_wins']}/48 ({qd['oracle_union_wr']:.1%})。"
      '这只是候选互补性诊断，不是可部署路由器的得分，也不是完整 QD 搜索或上下层协同结果。', '',
      f"只用公开 `regime_4` 的四折交叉验证静态路由探针，离线重组为 {routing['cross_validated_regime_router_wins']}/48 胜；"
      f"每折只选全局最佳技能的对照为 {routing['cross_validated_global_selection_wins']}/48。"
      '每个目标开局的标签均未用于拟合自己的路由选择，未使用 seed 或敌方隐藏位置。'
      '这是小样本上的离线诊断，没有新增原生路由对局；不能当作最终主算法或 LLM 路由成绩。'
      '当前粗分类与样本不足以稳定兑现事后并集，不能仅凭格子覆盖/互补胜局宣称学到了可调用的知识。', '',
      '**对原先两个疑问的回答。**', '',
      '底层 PPO 并非完全没有学：L15 同一起点 BC 102/200 → S0 121/200，配对净 +19、p=0.02949。'
      '本轮独立面板上 BC 与 S0 均 28/48，救/丢各 8；小面板未重现净收益，不能把单次 60.5% 当成已稳定达到的水平。'
      '当前循环回放和 chunk 检查通过；存在具体的采样性能损耗，但还不能据此声称整个 PPO 已被彻底验证。', '',
      '当前 QD 的已完成部分是档案与评分。L15 只有一个技能；本轮又检验了三个 PPO 候选，仍未执行档案驱动的迭代搜索，也未训练上层路由器。'
      '通向 90% 需要在相同环境与信息接口下先得到强教师/强起点、验证 PPO 增益、训练互补专家，最后验证可部署路由；目前没有证据保证能够达到 90%。', '',
      '旧规则 91.2% 使用原生单位与更丰富的共享观测；当前官方环境及局部 actor 输入不同。'
      '旧教师可以帮助学习，但必须先验证迁移，记录示范来源和预算，并让 BC/单向 RL/全方法共享可比较的先验。', '',
      '**审计与产物。**', '',
      f"{audit['paired_comparisons']} 个两两比较，每个 48/48 初态哈希一致；非法动作 0；登记源码与输入权重变化 0。"
      '严格重置实际通过 case seed 的 create_game/join_game 实现，名称更正见 [protocol_erratum.json](protocol_erratum.json)。', '',
      '- [逐项复核与配对统计](result_audit.json)',
      '- [主要结果与训练预算](summary.json)',
      '- [学习曲线 CSV](learning_curve.csv)',
      '- [候选互补性统计](candidate_archive_audit.json)',
      '- [交叉验证静态路由探针，离线重组](routing_probe.json)',
      '- [共同失败与互补胜局索引，仅含公开开局条件](failure_targets.json)',
      '- [源码与历史结果核查](source_audit.json)',
      '- [奖励尺度核查](reward_scale_audit.json)',
      '- [攻击掩码与奖励指标语义检查](reward_semantics_audit.json)',
      '- [CPU 时序检查](cpu_checks.json)',
      '- [协议](protocol.json)、[分析计划](analysis_plan.json)、[半程评估协议](midpoint_protocol.json)',
      '- [奖励、教师迁移、QD 和下轮实施建议](DESIGN_NOTES.md)', '']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({k:audit[k] for k in ['status','evaluation_games','training_env_steps','paired_comparisons','primary_comparisons']},indent=2))


if __name__ == '__main__':
    main()
