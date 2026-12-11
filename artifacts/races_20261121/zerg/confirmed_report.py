from analyze import *
from feedback import summarize
from pathlib import Path
def n(x):return f"{x:.1%}"
def summarize_r(s,name,alt):
    p=HERE/f'audit_{s}_{alt}_vs_{name}.json'
    if not p.exists():return None
    audit=read(p);summary=audit['strata'];main=summary['all'];o=audit['reference_win_loss_draw_vs_candidate']
    return f"""## {s} 独立整局确认

| 分组 | 局数 | {name} 胜 | {alt} 胜 |
| --- | ---: | ---: | ---: |
"""+"\n".join(f"| {tag} | {summary[k]['n']} | {summary[k]['before']} | {summary[k]['after']} |" for k,tag in [('all','全部'),('compact','集中出生'),('spread','分散出生'),('bane','带爆虫'),('without_bane','无爆虫')])+f"""

候选总体胜率 **{n(main['after']/main['n'])}**，Wilson 95% 区间 {n(main['win_interval'][0])} 至 {n(main['win_interval'][1])}。同一开局由未胜转胜 {main['gain']}，由胜转未胜 {main['loss']}，净变化 {main['delta']*100:+.1f} 个百分点，按对局自助法估计的 95% 区间为 {100*main['paired_bootstrap_interval'][0]:+.1f} 至 {100*main['paired_bootstrap_interval'][1]:+.1f} 点。所有回放及轨迹哈希、原生种子和初始状态均通过核验，首次不同动作前公开状态异常 {audit['first_state_different_before_actions']} 局。[完整配对统计]({p.name})
"""
def main():
    audr1=summarize_r('test','base','tree1');audr2=summarize_r('testB','tree1','forecast')
    docs=['# 虫族 5v5 训练与独立确认', '在 SMACv2 默认虫族 5v5 配置测试，每局使用原生 SC2，双方同阵容，难度 7。目标为从预先指定的 300 个新场景得到超过 85% 的胜率，至少需取胜 256 局。每轮只将开发数据交给上层。',audr1]
    if audr2:docs.append(audr2)
    if (HERE/'testD_R2_reference_Holm.json').exists():
        from audit import wilson
        bb=read(HERE/'audit_testB_forecast_vs_tree1.json')['strata']['all']['after'];cc=read(HERE/'audit_testC_screen_snipe_vs_forecast.json')['strata']['all']['before'];dd=read(HERE/'audit_testD_split_new_vs_forecast.json')['strata']['all']['before'];ww=bb+cc+dd;ci=wilson(ww,900)
        docs.insert(1,f"**虫族未达到85%。保留R2四拍前推。** 同一份冻结策略在三个互不重叠的300场面板依次取胜{bb}、{cc}、{dd}场；合计{ww}/900（{100*ww/900:.1f}%，Wilson 95%区间{100*ci[0]:.1f}%至{100*ci[1]:.1f}%）。R3拦截和R4两种部署在正式复测中均未取得足够的升级证据。")

    docs+=['''## 从轨迹学到了什么

- 第 260200000 局有两只跳虫和三只刺蛇。原库首次开火在游戏循环 30，对手在 22；我方共 20 次普通武器开火、对手 33 次，终局负。先后撤集结的同场分支，我方首次在 65、敌方在 86，我方 36 次、对方 23 次，终局胜。这个例子能解释为什么值得延迟接触。比较开火先后只在赛后进行。
- 第 260200001 局，原规则的一次友方爆虫消失同帧，附近敌方约损失 20 生命；换用集结策略后，两只敌方兵在该帧从 35 和 11 生命降到零。共五个含爆虫的回放场景中，`camp` 六次爆虫消失的敌方近邻掉血中位数 40.6，原规则五次为20。其他单位可能同拍造成伤害，且对方爆虫在 `camp` 分支也曾造成更高损失。[双视角复核程序](observer.py) · [开发爆虫事件](dev_native_bane.json)
- 刺蛇冷却≤8且最近可见敌人中心距离在 (5, 5.88] 时，开发回放有 291 次下停止命令，其中209次在随后的8个游戏循环实际开火；移动的169个窗口只有24次。两组局面不同。动作选择应保留这种原生射程边缘开火的机会。[逐循环统计](diagnose_edge.py)
- 用公开位置、对手运动与己方失血拟合追击目标。按开发开局分组留出后，1,202个敌方决策的第一目标命中率约81.7%。另以63个开发回放估计敌方武器就绪度，五个留下的开发种子平均误差2.21个游戏循环；恒定均值预测误差4.22。研究只在执行端输入拟合值，真实对手命令和冷却继续封存在回放审计端。[追击训练](fit_aggro.py) · [就绪时机训练](train_clock.py)
- 精确匹配公开决策前缀，获得625处分岔、1,421对不同动作；比较四拍全队换血及各分支后续整局胜负。按开发种子留出的139对明显差异中，模型预测方向正确约59%。该标签也受首个不同动作之后的多拍行为影响，不能全部归因于单个动作。[同前缀分岔学习](fit_branch.py)
''']
    if (HERE/'games/refine/tree1').exists():
        names=['single4','pair_end','triple_end','aggro_short','stall_glm','forecast','duelplan','value_attack']
        ref='tree1';docs.append('## 专项开发配对\n\n本表只计两臂均已完成的相同开局。平局归入未胜。'+
            '\n\n| 候选 | 完成配对 | 旧未胜转胜 | 旧胜转未胜 | 实际出现动作分岔 |\n| --- | ---: | ---: | ---: | ---: |\n'+
            '\n'.join(row('refine',ref,a) for a in names))
    a3=summarize_r('testC','forecast','screen_snipe')
    if a3:docs.append(a3)
    a4=summarize_r('testD','screen_snipe','split_new')
    if a4:docs.append(a4)
    secondary=summarize_r('testD','screen_snipe','crossplan_wing')
    if secondary:docs.append(secondary.replace('## testD 独立整局确认','## testD 预先冻结的次要部署'))
    if (HERE/'testD_Holm.json').exists():
        adjust=read(HERE/'testD_Holm.json')
        docs.append(f"同一R4对照的两个检验按Holm校正后，主比较 p={adjust['primary']:.4g}，次要比较 p={adjust['secondary']:.4g}。预先指定的主比较仍是仅改分散开局。第三面板未确认爆虫技能，R4测得的是同一候选库上的部署差；两项部署与已确认的R2另在本面板实际运行300次作同场对照。[校正统计](testD_Holm.json) · [次要对照预冻结清单](freeze_R4_secondary.json)")
    if (HERE/'testD_R2_reference_Holm.json').exists():
        hh=read(HERE/'testD_R2_reference_Holm.json')
        docs.append('## 同面板与已确认R2的附加对照\n\nR3在上一预留面板未通过后、读取本面板任何胜负前，登记了300局R2实跑参照。两项既定R4部署均使用同一份完整参照，分组可在各自审计文件复核。')
        for arm,caption in [('split_new','主部署'),('crossplan_wing','次要部署')]:
            p=HERE/f'audit_testD_{arm}_vs_forecast.json';v=read(p)['strata']['all']
            docs.append(f"{caption}对R2为 {v['after']}/{v['n']} 对 {v['before']}/{v['n']}，挽回{v['gain']}、退化{v['loss']}，净{100*v['delta']:+.1f}点，配对95%区间 {100*v['paired_bootstrap_interval'][0]:+.1f} 至 {100*v['paired_bootstrap_interval'][1]:+.1f}点，附加检验族Holm校正 p={hh[arm]:.4g}。[完整整局比较]({p.name})")
        docs.append('[附加参照预登记](freeze_R4_R2_reference.json) · [附加检验校正](testD_R2_reference_Holm.json)')
    if a3:
        docs.append("第三轮未将爆虫干预纳入默认技能库。独立配对挽回8场、退化10场；无爆虫186场全部逐步动作、公开状态与终局相同，有爆虫114场中79场实际改变行为。开发中帮助跳虫拦截的成功案例应保留作条件性证据。[逐步等价核验](conditional_testC.json)")

    docs.append('''## 爆虫专项与刺蛇反例

18个带爆虫的新开发开局，旧前推6胜，绑定拦截者并允许后排够伤害时安全远射的候选12胜。配对6局由未胜转胜，0局由胜转未胜。没有敌爆虫进入视野时直接沿用旧前推动作。该定向样本的12/18只反映带爆虫的开发条件。[第三轮冻结清单](freeze_R3.json) · [执行合同](intercept.py)

| 开发原生回放 | 原策略 | 跳虫拦截及后排分开 | 最终结果 |
| --- | --- | --- | --- |
| 260204009，敌爆虫消失同一游戏循环 | 附近我方损失105生命，2只死亡；整局我17次、敌15次普通开火 | 附近损失55生命，1只死亡；整局我18次、敌9次普通开火 | 平→胜 |
| 260204017，两次敌爆虫消失 | 附近同帧分别损失110、55生命 | 分别损失35、50生命，全局我方普通开火11→15次 | 负→胜 |
| 260204005，第二次敌爆虫消失 | 附近同帧损失23生命 | 附近损失35生命 | 负→负 |

密集交火可有其他同拍伤害，表内数值采用附近单位实际血量变化；相同观察者复查两分支。另两组核查开局，干预与原策略均胜且爆虫事件相同。[事件记录](devB_bane_true_events.json)

刺蛇射程边界的直接对照比较同一决策前缀。强制前进的24组开发对局，14胜变9胜（1局挽回、6局退化）。首次分岔的30个可观测刺蛇窗口中，原策略下一拍27次重置武器冷却，强制前进为0次。反过来，把原策略打算移动的刺蛇强制停住，在部分窗口增开了火，但整局也有退化。实际开火窗口是局部机制，整局仍决定技能是否采用。[计数与具体步号](devB_edge_audit.json)

运用开发轨迹估计敌方增援时机。当场上只见一至两名敌人时，预测未来三拍是否另有两名进入团队视野。按15个开发种子留出，同条件的2132个窗口中实际发生率11.8%，预测为高风险的109个窗口中有92个实际发生。将这个信号机械地用于等待，未在首批24组开发整局取得新增胜局，未选作默认调度。[预测模型](arrival_model.json)''')
    from crossing_audit import info
    cs=info().get('wing')
    if cs and cs['n']==24:
        docs.append(f"## 上下层部署交叉对照\n\n24个相同开发开局下，旧库配旧部署{cs['old_upper_old_lower']}胜、配侧翼部署{cs['new_upper_old_lower']}胜；加入推演及爆虫拦截的候选库配旧部署{cs['old_upper_new_lower']}胜、配侧翼部署{cs['new_upper_new_lower']}胜。两库上改部署的净收益相差{cs['interaction_wins']}局，整局自助95%区间为{100*cs['paired_bootstrap_interval'][0]:.1f}至{100*cs['paired_bootstrap_interval'][1]:.1f}个百分点。该结果支持继续检验条件化部署，未获得确认性非零交互。第四轮将候选部署收窄为分散开局才改后角集结。[完整交叉表](crossing_devC_audit.json) · [第四轮冻结清单](freeze_R4.json)")
    docs.append('''## 单兵到多兵的补充训练

针对己方只剩一、二、三只的真实残局，用各自独立的 64×32 神经网络学习候选动作价值。训练样本分别为 4,781、12,583、19,304 个去重动作，分别覆盖79、77、78个开发开局。输出改变一只单位的一拍动作；所有验证均保留对应人数从未触发的整场。[三份网络、开发验证与逐局分岔](虫族残局神经技能.md)

仅在一个单位改换开火目标、其他四个单位动作相同且整个公开前缀相同的开发分岔中，找到34对更集中与更分散的目标方案，来自27个开局。更集中一侧的后续平均胜负更好4对，分散一侧更好1对，其余29对相同。大部分分岔发生在五人仍存活时，后续策略也可能不同。[目标分配案例](dev_target_only_prefixes.json)''')
    docs.append('''## 运行与复核

每一个已完成的对局保存在 `games/<面板>/<候选>/<编号>/`，包含原生回放 `episode.SC2Replay`、按决策步压缩的公开轨迹 `trace.gz`、含结果与 SHA-256 的 `result.json`。为了训练技能，有意比较相同开发场景的多个分支；这些分支不计作独立样本。GLM只作反馈与策略提案。拟合的树、回报模型、计时和目标预测器均在本地训练。300是独立整局场景数；神经网络目前各使用一次固定初始化拟合，跨训练初始化稳定性仍待验证。

[技能合同及运行入口](虫族技能合同.md) · [开发与确认协议](protocol.json) · [第一轮冻结清单](tree1_lock.sha256) · [第二轮冻结清单](freeze_R2.json)''')
    (HERE/'虫族训练结果.md').write_text('\n\n'.join(d for d in docs if d)+'\n')
def row(s,ref,a):
 v=summarize(s,ref,a);o=v['outcomes'];return f"| {a} | {v['paired']} | {o.get(1,0)} | {o.get(-1,0)} | {sum(v['first_action_changes_by_outcome'].values())} |"
if __name__=='__main__':main()
