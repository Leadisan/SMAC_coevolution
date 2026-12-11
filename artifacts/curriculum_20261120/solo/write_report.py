from run_solo import HERE,read


def table_row(name,s):
    return f"| {name} | {s['n']} | {s['before_wins']} → {s['after_wins']} | {s['gained']} / {s['lost']} | {s['anchor_net_improved']} / {s['anchor_net_worse']} | {s['anchor_same_time_to_fire']} |"


if __name__=='__main__':
    v=read(HERE/'second_validation.json');sample=read(HERE/'coverage_validation.json')
    diag=read(HERE/'drill_validation.json');decision=read(HERE/'final_admission.json')
    stream=sample['screening'];true=sample['comparisons']['true'];hidden=sample['comparisons']['hidden']
    a=true['shoot'];b=true['baseline'];chg=a['anchor_delta_sums'];metrics=v['extra']['specialty']['shoot']
    new=v['confirm2'];group=v['target2']
    note=('达到预登记的局部试用条件，可在这类残局中调用。' if decision['pilot_local_specialty'] else
         '独立自然残局没有满足预登记的局部试用条件，保留为研究候选。')
    claim=('自然机会达到预设24局。' if decision['broad_natural_coverage'] else
          f"按冻结上限停止，自然1v1比原定24局少{24-stream['target']}局。")
    lines=[
        '# 神族单兵接战与冷却走位',
        '',
        f"使用自然进入的5v5残局训练了一个接战选择器，并从失败轨迹中学出追猎者对狂热者的冷却走位条件。{note}{claim}默认5v5部署继续使用原来的 split_muster。",
        '',
        '## 已实现的两个动作规则',
        '',
        '| 技能 | 谁和什么目标能启动 | 每拍执行和交接 |',
        '| --- | --- | --- |',
        '| 单兵接敌与攻击 | 我方仅剩一个单位、观察到一个敌方单位，兵种对在开发集中至少有3局支持 | 根据学习出的攻击条件，对合法目标下攻击命令，否则在合法四向移动中选预计最接近目标的一步。无改善路线或观测条件变化即交回原部署。 |',
        '| 追猎者对狂热者的冷却走位 | 我方仅剩追猎者、只看见一名狂热者，武器冷却超过8游戏循环，中心距离不超过3.5 | 选择能拉远距离的合法方向，且预测落点仍在本方可下攻击命令的范围内。下一拍重新检查，恢复攻击机会时接回射击。观察不到目标、可见敌人增加等情况结束此技能。 |',
        '',
        '敌方冷却和不可见敌人数量仅用于离线核验。线上看到一名敌人可能仍有其他敌人。每局重新创建执行器，运行入口、模型和训练标签可直接复用。[技能合同](skill_contract.json) · [执行器](contact_v2.py) · [接战模型](learned_model.json) · [走位参数与训练比较](special_frozen.json)',
        '',
        '## 技能怎样学出',
        '',
        '在41个原部署自然进入的真实1v1残局中，从开局重放到同一决策前缀，核对初态、公共状态、合法动作、原指令和控制器记忆。基线胜22局。用791个真实决策训练单节点分类树和四向排序。8个候选特征中保留可下攻击指令；4种方向排序中保留一步可达位置到目标最近。按独立对局分四折，766个攻击标签、25个接近标签都复现。持续待敌仅胜21局，低血盾冷却停一拍胜22局。后者有28局改变动作，没有翻转胜负。',
        '',
        '第一次独立96局，原部署76胜，学习出的初版75胜。两局动作差异均发生在训练中从未见过的追猎者对狂热者对位。第140620052局第53拍，追猎者血盾160、冷却20.75，敌人距离1.61。保持攻击取代向北移动，四拍内多挨16点血盾，最终由胜转负。第140620023局也因此多挨16点。两局后来转作专项开发，此后只在另外的开局验收。GLM建议的“处于原生射程而攻击动作不可用时停驻”在该96局为76胜，独立样本没有复现预想的局部增益。[第一轮配对记录](fresh_learned_verified_shots.json) · [射程边界复验](fresh_edge_verified_shots.json)',
        '',
        '加入另外5个历史开发开局，得到7个追猎者对一名可见狂热者的专项配对，6个是真1v1，1个还有未见敌人。保持攻击、冷却追近、触发半径1.5、2.5、3.5依次胜3、3、3、5、5局；原部署4胜。3.5与2.5同胜，比较第一处动作分岔到下次可观察开火（或终局）的己方血盾损失后选择3.5；相对维持攻击少损失80点。该参数随即冻结。相对维持攻击，7局中6局四拍换血改善，0局恶化，对手逐循环实测少出手6次，7局下次我方可观察开火时间均相同。[开发轨迹和条件选择](special_frozen.json) · [重新统计的敌方出手](second_validation.json)',
        '',
        '## 整局与残局分别检验',
        '',
        '| 新场景 | 原部署胜局 | 修订技能胜局 | 胜负翻转 | 行为证据 |',
        '| --- | --- | --- | --- | --- |',
        f"| 常规随机5v5，96局 | {new['whole_game']['before_wins']} | {new['whole_game']['after_wins']} | 0 | 31局出现单兵观察，28局实际执行学习的动作，31局首次开火时机相同。第140630074局走位少损16点、敌少出手1次。 |",
        f"| 起始阵容为追猎者和狂热者混编，64局 | {group['whole_game']['before_wins']} | {group['whole_game']['after_wins']} | 0 | 16局执行通用接战，首次开火时机都与原部署相同；没有目标专项对位。 |",
        '',
        f"为补足稀有专项机会，预先生成最多768个真实、镜像兵种的完整5v5开局，双方各1–2只追猎者和3–4名狂热者。按种子次序筛过{stream['screened']}局，{len(stream['public_cases'])}局有可部署的公共触发，首次触发时有{stream['target']}局经离线确认双方确实各剩一个单位。其他{len(stream['public_cases'])-stream['target']}局保留为有隐藏敌人的风险案例。筛选只看首次机会、从未按胜负扩样；每个入选开局均从开局复演，动作分岔之前核对状态、基线动作、控制器记忆。每个开局只计一次。",
        '',
        '| 条件与参照 | 配对局 | 参照胜 → 技能胜 | 转胜 / 转负 | 四拍净换血改善 / 恶化 | 下一次开火同拍 |',
        '| --- | --- | --- | --- | --- | --- |',
        table_row('真实5v5残局，相对维持攻击',a),
        table_row('真实5v5残局，相对原部署',b),
        table_row('有未见敌人，相对维持攻击',hidden['shoot']),
        table_row('受控原生1v1，相对维持攻击',diag),
        '',
        f"在这{a['n']}个确认的真实5v5残局中，相对维持攻击，走位后四拍合计己方血盾损失变化{chg['taken']:+g}、对手血盾损失变化{chg['dealt']:+g}，两者合计净换血变化{chg['exchange']:+g}。玩家二离线回放测得敌方出手变化{chg['enemy_shots']:+g}次。局部改善按至少1点血盾计，按整局配对的双侧符号检验 p={a['anchor_local_exact_sign_p']:.4g}。比较对象为原部署时，四拍合计净换血变化{b['anchor_delta_sums']['exchange']:+g}。[固定抽样协议](coverage_protocol.json) · [逐局证据与结果](coverage_validation.json)",
        '',
        '受控1v1另起32局，在同一张原生32×32地图、相同难度和操作步长下，双方分别固定为一只满血追猎者和一名满血狂热者，随机化坐标和朝向并覆盖4档初始距离。持续攻击0胜、冷却走位32胜。四拍中己方合计少损520、对手少损65，净换血增加455。32局的下一次实际开火都在同一拍。该检验隔离了机制，标准5v5整局胜率需看上表两组独立部署。[受控参数](drill.json) · [32对原生结果](drill_validation.json)',
        '',
        '血盾换血按同一窗口起终点的总生命加护盾变化计，含护盾恢复和提前死亡，不能把攻击命令数解释为命中数。己方出手使用存活单位的冷却重置，敌方出手只采信玩家二逐游戏循环的回放。早期原始结果中 windows[].shots[1] 是我方视角不可用的敌方字段；分析请使用已复核的逐局文件或 enemy_fire.json。[原始字段和复核方法](enemy_observe.py) · [最终能力判定](final_admission.json)',
    ]
    (HERE/'单兵技能与复测.md').write_text('\n'.join(lines)+'\n')
