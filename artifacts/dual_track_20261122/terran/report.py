from audit import HERE,read
def percent(x):return f'{100*x:.1f}%'
def result(s):return f"{s['candidate_wins']}/{s['n']}（{100*s['candidate_wins']/s['n']:.1f}%）"
def main():
    cv=read(HERE/"confirmation_summary.json");a=cv['results']['both_tracks'];s=a['all']
    pilot=read(HERE/'pilot_summary.json')['results'];dev=read(HERE/'dev_summary.json')['results']
    tree=read(HERE/'tree.json')['fit_summary'];validation=read(HERE/'validation.json')['baseline_vs_tree'];split=read(HERE/'partition_audit.json')
    binding=read(HERE/'binding_audit.json');assert len(binding)==2
    rows=read(HERE/'confirmation_pairs.json')['both_tracks'];touch_losses=sum(r['base']!='win' and r['divergence'] is not None for r in rows)
    shift=s['candidate_wins']-s['baseline_wins'];goal=s['candidate_wins']>=270
    folds='、'.join(f"{a[k]['baseline_wins']} → {a[k]['candidate_wins']}" for k in cv['splits'])
    lines=["# 人族 5v5 双线交互训练",
        "",
        f"三组各 100 个新开局中，冻结的原部署 {s['baseline_wins']}/300，组合部署 **{result(s)}**。三组胜局分别为 **{folds}**。两版实际改动 {s['changed']} 个开局，挽回 {s['rescued']} 局、丢掉 {s['lost']} 局。实际改令只覆盖 {touch_losses} 场原来未胜的比赛，即使这些对局全部转胜且原胜全部保住，固定这批改令机会最多可到 {s['baseline_wins']+touch_losses}/300。{'达到' if goal else '未达到'}本次 270 胜目标。按完整对局的双侧配对精确检验 p={s['paired_p']:.3g}，组合胜率的 Wilson 95% 区间为 {percent(s['wilson95'][0])} 至 {percent(s['wilson95'][1])}。", "",
        "## 两条线各学了什么", "",
        "**新技能 · 交替接火。** 一名队友上一拍明确点选一个可见敌人，随后武器重新进入冷却。当前若出现火力空档，只让一名就绪同伴接过这个敌人。宽版接受约四发内可清除的敌人，窄版限定为约两发、没有其他就绪队友已经投入，而且接火不耽误更好的已有射击。24 个开发开局中三版均 21 胜，宽版改 10 局，窄版改 3 局，按预定并列条件冻结窄版。上一拍点靶和冷却跳变仅能支持发射归因。", "",
        f"**现有技能 · 训练深度二的改靶决策树。** 纯地面阵容提出按能减少的敌方还击重新分靶，有医疗机时提出集中攻击受治疗的敌兵。候选在与基线首次发出不同命令时交给树决策。训练输入包含拟改令射手的兵种、血量、冷却、威胁数，以及敌靶兵种、距离、同靶支援和所需发数。{tree['n']} 个开发配对中有 {tree['raw_opportunities']} 个实际机会。最终树仅在拟改令名单按编号排首的单位是陆战队员且其处于至少三个可见敌方地面兵的射程时采纳新分配，其余保留原部署。训练净增 2 胜，另 {validation['n']} 个开发开局采纳 {validation['used']} 次，双方均 {validation['base']} 胜。树学习是否接受这组执行者和目标，具体候选名单和敌靶由两个已有分配器产生。", "",
        "## 按相同开局拆开两条线", "",
        "| 24 个独立开局 | 胜局 | 相对原部署实际改令 | 挽回 / 丢胜 |","|---|---:|---:|---:|",
        "| 原部署 | 19 | — | — |"]
    for arm,name in [('relay_guard','只加新技能'),('target_tree','只开决策树'),('both_tracks','树与技能组合')]:
        u=pilot[arm]['all'];lines.append(f"| {name} | {u['candidate_wins']} | {u['changed']} | {u['rescued']} / {u['lost']} |")
    lines+=["",f"先冻结四臂，再开封这 24 局。另在尚未汇总这些胜负时登记三组各 100 局，仅比较原部署和组合部署。这次 300 局组合中，上层树有 {s['tree_offered']} 局收到实际不同的改靶方案、接受 {s['tree_approved']} 局，窄接火技能实际发出替代动作 {s['relay_applied']} 局。组合会改变后续状态和机会，两个次数可以重叠。","",
        "## 失败反思与单拍验证","",
        "开发基线的 3 场失利都没有触发接火。第一次死亡前一拍，三场都没有能点选的敌方地面目标。由此另试一次提前补位：伤员受压时，派出没有就绪射击机会的一名健康队员，向同一威胁前移一拍。24 个开发开局 21 → 20 胜，行动改变 7 局，未挽回失利，丢掉 1 胜。在原先输的 3 局中有 2 局真正前移，均仍输。该版本只用于开发探索。","",
        "另从开发轨迹选出两个开局，指定两名均有合法菜单的执行者以及两个合法敌靶，安排原分配、只换执行者、只换敌靶和两者均换四格，只改一拍再回原部署。272222021 第 22 拍的四格依次负、胜、胜、胜。原本留着北移任务的 u0 换成主射手就能获胜，维持 u2 为射手、改打 e0 也能获胜。272202058 第 22 拍同样的四种干预都胜，四拍后己方总血均为 388。执行者和目标在第一局各自可以起作用，第二局改变命令没有改变胜负。","",
        "## 复核与处置","",
        f"本轮新跑 800 场原生完整游戏，含开发四臂 96 场、独立四臂 96 场、单拍四格 8 场和正式两臂 600 场。新开发、24 局独立比较、300 局确认的种子和具体出生配置与所核对的 {split['prior_distinct_terran_seeds']} 个既有人族种子及彼此均不重叠。正式 600 场逐局核对同初态、分岔前公开观测、合法动作、回放与轨迹哈希，记录 {cv['native_action_error_messages']} 条引擎动作错误。终局超时按平局计，平局计入分母。","",
        "本轮保留原部署作为对照。接力技能与改靶树分别保留为专项候选。下次上层优先比较同一受压者附近的可选射手和敌靶，用从原开局重放的四格结果检验换人和换靶各自贡献。开发案例和提示词见同目录《下次开发轨迹反馈》。"]
    (HERE/'人族双线训练结果.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
