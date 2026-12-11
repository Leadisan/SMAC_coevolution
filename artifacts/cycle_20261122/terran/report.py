"""Write the Chinese research report from locked native comparisons."""
from summary import P,rows,gettrace,features
import json,statistics
def read(f):return json.loads((P/f).read_text())
def rate(x):return f'{x*100:.1f}%'
def ci(v):return '–'.join(rate(x) for x in v)
def report():
    main=[];last=None
    for panel in ['A','B','C']:
        f=P/(panel+'_confirmation.json')
        if not f.exists():continue
        data=read(f.name);main.append((panel,data));last=data
    assert last is not None
    lines=[]
    for panel,d in main:
        for st,k in d['blocks'].items():
            lines.append(f"| {st} | {k['base_wins']}/{k['n']} | {k['new_wins']}/{k['n']} | {k['gain']} / {k['lost']} | {ci(k['wilson95'])} |")
        q=d['pooled'];lines.append(f"| **{panel} 汇总** | **{q['base_wins']}/300** | **{q['wins']}/300** | **{q['gain']} / {q['lost']}** | **{ci(q['wilson95'])}** |")
    paired='\n'.join(lines);q=last['pooled'];st=main[-1][0];arm=last['training_model']['arm']
    corr=read('R2_support_shot_vs_champ.json')['stats']['all']
    secs=[]
    for f,t in [('R1_endgames.json','end'),('R1_shot_timing_matrix.json','glm'),('R1_repeated_vs_single.json','repeated'),('R3_comparisons.json','factor'),('Special_battery_focus_vs_support_shot.json','spec'),('R2_training_seeds.json','seeds'),('R4_late_validation.json','r4'),('B_revision_vs_first.json','B')]:
        if not (P/f).exists():continue
        d=read(f)
        if t=='end':
            out=[]
            for a in ['solo_hold','pair_only']:
                e=d[a];w=e['paired'];v=e['summed_windows']
                out.append(f"| {'单兵' if a=='solo_hold' else '双兵'} | {e['eligible']} / {w['changed']} | {w['base_wins']} → {w['new_wins']} | {v.get('own_shots_from_cooldown')} | {v.get('own_loss')} | {v.get('visible_enemy_loss')} |")
            secs.append("### 单兵与双兵残局\n\n从 R1 的 96 个完整标准开局重演，己方剩恰好一名或两名射手且有可见地面敌人时才能变更，没有触发条件的局面沿用冻结冠军。八拍指标从实际首分岔开始，敌损只统计相邻两帧均可见的同一目标；终局最后一步的原生精确掉血在压缩帧中不可恢复。\n\n| 技能 | 有机会局数 / 改动作局数 | 机会局胜数 | 八拍己方开火（旧、新） | 己方掉血 | 连续可见敌人掉血 |\n| --- | ---: | ---: | --- | --- | --- |\n"+'\n'.join(out)+f'\n\n[逐局专项](./{f})')
        elif t=='glm':
            a=d['summary'];secs.append(f"### GLM 的一拍时机假设\n\n对 R1 全部 {d['sample']} 个有医疗机的标准开局，实际出现 {a['champ']['opportunities']} 次三支共同的首个机会。同一射手、同一目标立即开火、原冠军执行一拍后重判、维持原动作的整局胜数分别为 {a['glm_now']['wins']}、{a['glm_later']['wins']}、{a['champ']['wins']}。在共同可观察的下一拍，对应射手实际开火 {a['glm_now']['next_release']}、{a['glm_later']['next_release']}、{a['champ']['next_release']} 次。延迟后只有 {a['glm_later']['executed_at_following_step']} 次仍满足原绑定条件。272200039 第 16 拍立即让 u3 打 e1 翻胜，延迟后同一机会消失。[三支动作与冷却](./{f})")
        elif t=='repeated':
            v=d['fire_trial_champ'];a=d['fire_once_champ'];t2=d['fire_trial_fire_once']
            secs.append(f"在同一批有医开发开局，原冠军 {a['whole']['base_wins']} 胜、整局只改一拍 {a['whole']['new_wins']} 胜、重复允许合理首发 {v['whole']['new_wins']} 胜。持续与单次直接比较为 {t2['whole']['gain']} 翻胜、{t2['whole']['lost']} 丢胜。272200015 在第 11 拍只改一条掠夺者指令已可翻胜；272200036 的单次干预仍负，后续也应用规则才赢。[首动作、持续部署与负例](./{f})")
        elif t=='factor':
            g=d['factorial'];m=d['medical_guard'];ss=g['wins']
            secs.append(f"### 两因素复测与低血撤离\n\nR3 的 {g['n']} 个分散有医开局内，原冠军、只保留首发、只让支援者响应失血队友、两项合用分别赢 {ss['champ']}、{ss['support_shot']}、{ss['role_trial']}、{ss['coord_combo']} 局。两项作用的差中差 {g['interaction']*100:+.1f} 个百分点，按整局配对重采样区间 {ci(g['paired_bootstrap95'])}。在 R3 全 96 局，限自动索敌场合的低血撤离守卫 {m['safety_fire']['total_wins']} 胜，扩展到所有开火命令 {m['safety_all']['total_wins']} 胜，第一轮部署 {d['full_champion_comparison']['new_wins']} 胜。[四臂与独立标准开局](./{f})")
        elif t=='spec':
            a=d['stats']['all'];secs.append(f"用 7000 个自然生成的开发开局依序选出前 32 个集中、无陆战队、至少两只掠夺者及两架医疗机的专项局。检验让队友进入能同时指定同一目标的位置。对照 {a['base_wins']}/32、候选 {a['new_wins']}/32，{a['gain']} 翻胜、{a['lost']} 丢胜。该条件在自然分布下稀少，不能把这个百分比并入标准整局胜率。[专项配对](./{f})")
        elif t=='seeds':
            z=d['training_seeds'];secs.append('R2 相同 64 个开局下，三个训练种子 '+ '、'.join(f"{k} 得 {v['wins']}/64" for k,v in z.items())+'。相同表决结果共用同一条实际轨迹；独立环境开局数为 64。[分训练种子核验](./'+f+')')
        elif t=='r4':secs.append(d['paragraph']+'[标准开局复测](./'+f+')')
        elif t=='B':
            a=d['pooled'];secs.append(f"第二轮与第一轮在 B 的同一批场景也直接比较，第一轮 {a['base_wins']}/300、第二轮 {a['wins']}/300，{a['gain']} 翻胜、{a['lost']} 丢胜，配对精确 p={a['paired_exact_p']:.4g}。[同开局跨版本比较](./{f})")
    if (P/'outcome_early_audit.json').exists():
        folds=read('outcome_early_audit.json')['folds']; value=read('outcome_model.json'); hold={k:[sum(v[k][m]*v[k]['n'] for v in folds)/sum(v[k]['n'] for v in folds) for m in ['brier','constant']] for k in folds[0]}
        secs.append(f"### 胜算门控的依据与局限\n\n从 {value['train_scenes']} 个首轮部署的开发场景（其中 {value['loss_scenes']} 局非胜）拟合三组按整局 bootstrap 的逻辑回归。输入仅有当拍团队可见的位置、血量、就绪状态、近期双方掉血及已见敌人记忆。四折按原生场景分割，第一拍模型与恒定胜率的 Brier 为 {hold['step1'][0]:.4f} 对 {hold['step1'][1]:.4f}，前 19 拍 {hold['step1_to19'][0]:.4f} 对 {hold['step1_to19'][1]:.4f}，第 19 拍以后 {hold['after_step19'][0]:.4f} 对 {hold['after_step19'][1]:.4f}。整局发展的后半段更易预测。三个训练种子中，两次选择在原部署胜算不高于 0.90 时改为共同射程，一次选择医疗。首次真正产生命令差异才决定是否切换，防止高胜算本身被错当作干预收益。[训练样本与参数](./outcome_model.json) · [前期分组检验](./outcome_early_audit.json) · [配对介入学习](./risk_gate_fit.json)")
    if (P/'R3_risk_validation.json').exists():
        secs.append(read('R3_risk_validation.json')['paragraph']+'[三支开发核验](./R3_risk_validation.json)')
    if (P/'development_library_coverage.json').exists():
        lib=read('development_library_coverage.json');a=lib['R1'];b=lib['R2']
        secs.append(f"在 R1 前 48 个自然开局的 {a['n']} 个有医场景中，12 个行为策略取每局事后最好者可覆盖 {a['oracle_wins']} 局；持续首发单独覆盖 {a['wins']['fire_trial']} 局。R2 前 64 个自然开局的 {b['n']} 个有医场景中，6 个部署的事后上限为 {b['oracle_wins']} 局，272201063 对这 6 种部署均告负。前者反映调度还有可回收的胜局，后者暴露当前候选库的空缺。实验中的策略无法预知结局。[已测试行为库对开发败局的覆盖](./development_library_coverage.json)")
    if (P/'ground_counterexamples.json').exists():
        secs.append('无医分散开发局 272220011 的第 15 拍，一名满血陆战队员在冷却尚余 12.66 循环时改向南移，整局翻胜；在同局独立分支，仅在第 23 拍给另一名陆战队员换合法目标也能翻胜。272202007 的陆战队员只差 1.73 循环就能开火，相似的短撤使后 8 拍己方少打 1 发、可见敌人掉血 159 → 107，赢局变负。把原命令是否该保留作为下一轮的时机条件。[原生动作分岔与反例](./ground_counterexamples.json)')
    if (P/'startup_vs_continuation_native.json').exists():
        secs.append('随后逐拍恢复“马上要开火”的原动作，272202007 恢复胜利，却在 272220011 第 16 拍打断了本应继续的撤离，导致再度失利。把相同条件移到首次真正分岔、允许整个三拍动作完成，两局在直接原生复演中均获胜。这个结论仅定位这两局的干预阶段，其余新开局另作验证。[原生三种时机对照](./startup_vs_continuation_native.json)')
    ground=[]
    for stage in ['R1','R2','R3','R4','R5']:
        path=P/f'{stage}_ground_returns.json'
        if path.exists():
            obj=read(path.name); v=obj['all_ground']; g=obj['by_opening']; cols=[]
            for shape in ['compact','spread']:
                v1=[q for k,q in g.items() if k.startswith(shape)];cols.append(f"{sum(i['base'] for i in v1)} → {sum(i['new'] for i in v1)} / {sum(i['n'] for i in v1)}")
            ground.append(f"| [{stage}](./{path.name}) | {v['base']} → {v['new']} / {v['n']} | {cols[0]} | {cols[1]} | {v['rescued']} / {v['lost']} |")
    if ground:secs.append('### 无医疗机阵容的目标分配\n\n保留原移动与可一击终结的攻击；当已有合法射击命令时，尝试用一轮齐射能压掉多少敌方还击来选靶。R5 的 128 个自然开发开局整体生成，所有 72 个无医场景单列，集中/分散按原生出生位置度量。R1–R4 用于形成假设；R5 在该执行器冻结后才开展。表中为原冠军 → 候选 / 开局数。\n\n| 开发组 | 无医 | 集中 | 分散 | 翻胜 / 丢胜 |\n| --- | --- | --- | --- | --- |\n'+'\n'.join(ground))
    from extra_sections import sections
    secs.extend(sections())
    if (P/'promotion_decision.json').exists():secs.append('五个后续候选在最后 96 个独立开发开局的净收益都不高于 B。按预定比较结束训练，保留第二轮冻结候选 `join_line`；正式三段的平均胜率仍是 87.7%，旧冠军与 B 的配对差异仍有不确定性。R5 上 B 的 87/96（90.6%）单列为开发复验。[本轮选择与证据](./promotion_decision.json) · [种子隔离](./data_partition_audit.json)')
    details='\n\n'.join(secs);deployed='超过' if q['wins']>270 else '未超过'
    content=f"""# 人族 5v5 连续训练与独立配对

最新冻结执行器 **{arm}** 在三段各 100 个新开局中赢了 **{q['wins']}/300（{rate(q['wins']/300)}）**，点估计{deployed} 90%。95% Wilson 区间为 {ci(q['wilson95'])}；同一批场景上的旧冠军为 {q['base_wins']}/300。旧冠军上次独立测试的 263/300（87.7%）用于交代研究起点，本轮改善量按本轮同场景配对计算。[最新独立确认](./{st}_confirmation.json) · [可调用执行器](./{arm}.py)

| 确认清单 | 冻结旧冠军 | 本轮候选 | 翻胜 / 丢胜 | 候选 95% Wilson 区间 |
| --- | ---: | ---: | ---: | --- |
{paired}

每段由独立场景生成种子发起，三段共 300 个不同 SC2 游戏种子。单位分布、出生位置生成、游戏难度 7、200 决策步、8 游戏循环及原生单位属性固定。每局校验双方实际单位类型与属性、动作掩码、首个动作分岔之前的完整公开轨迹、重放和轨迹摘要。平局与超时记非胜。同一段中各候选配同一个旧冠军。跨段百分比按等权汇总。正式局均未进入拟合或交给 GLM。[环境和清单](./protocol.json) · [开发种子更正](./development_panels.json)

技能的执行者、目标、启动条件、结束和核验分别列在[可执行技能合同](./技能合同.md)。

## 从失败与成功中训练

第一批 R1 96 个开发开局，旧冠军赢 84，含医疗机 32/42，无医疗机 52/54。10 个含医疗机败局中，8 局在第一次演员掉血时医疗机就在治疗距离且已发治疗命令。由此训练能否让后排在可承受回击时抢一次实际开火。272200015 第 11 拍，让一名掠夺者从向西移动变成攻击合法目标，后 8 拍全队开火 2 → 5 次，己损 12 → 6、可见敌损 16 → 32，负转胜。272200006 反过来，受压者额外撤退后己损 96 → 105，敌损和开火次数不变，胜转负。

第一次基于 13 个有医开局做三训练种子投票，投票结果等于冻结冠军。扩展到前 48 个开局中的 19 个有医样本后，三次整局 bootstrap 分别选择持续首发、进入共同射程、持续首发。投票部署为有医时保留可负担的首发、无医沿用冠军。到预先指定的 R2 前 64 局，冠军 {corr['base_wins']} 胜、新部署 {corr['new_wins']} 胜（{corr['gain']} 翻胜、{corr['lost']} 丢胜）。A 组锁定说明一处把净增 1 混写为翻胜数，独立校验记录为 2 翻胜、1 丢胜。[三训练种子和参数](./enroll_roster1.json) · [R2 逐局](./R2_support_shot_vs_champ.json) · [锁定勘误](./A_freeze_erratum.json)

R2 对局 272201062 中，陆战队员只剩 27/45，原来的移动能退出对方原生射程，停下要靠自动索敌，医疗未接、也没有立即支援。这导致了下一轮低血撤离守卫。272201054 中 100/125 的掠夺者有治疗正在覆盖，直接攻击有合法目标，保留了这次进攻。回放比较将射击认定为原生武器冷却重新启动，命令被接受与实际开火分别核验。

{details}

实验中 GLM 提出可检验的调用条件，实际参数和调度器在本机根据配对轨迹拟合。三种训练随机种子及每段独立游戏场景种子用途不同。既有同号的 D/V/X 队列只保留已启动的 71 场基础设施烟测，均未用于诊断、训练或评估。
"""
    (P/'人族新一轮训练与复测.md').write_text(content)
if __name__=='__main__':report()
