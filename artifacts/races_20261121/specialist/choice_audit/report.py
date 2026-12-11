from audit import DEST,read
from collections import Counter
def main():
    data=read(DEST/'trajectory_results.json');dev=read(DEST/'D_mechanism.json')
    stats=data['groups'];rows=[]
    names={'V_first_choice':'V，全队一次','V_each_choice':'V，每名追猎者一次','V_each_vs_first':'V，每人一次对全队一次','X_each_choice':'X，每名追猎者一次'}
    for name,labels in stats.items():
        for cls,zh in [('all','全部合格开局'),('no_colossus','无巨像'),('with_colossus','有巨像')]:
            g=labels[cls]
            if not g['n'] or (name.startswith('X') and cls=='all'):continue
            rows.append(f"| {names[name]} | {zh} | {g['n']} | {g.get('different_games',0)} / {g.get('actors_at_first_divergence',0)} | {g.get('next_old_shots',0)} → {g.get('next_new_shots',0)} | {g.get('full_four_old_shots',0)} → {g.get('full_four_new_shots',0)}（{g.get('complete_four_actor_windows',0)}） | {g['base_wins']} → {g['new_wins']} | {g['rescued']} / {g['dropped']} |")
    records='\n'.join(rows);opprows=[]
    for name,opps in data['all_observed_interventions'].items():
        if not opps:continue
        flat=[q for r in opps for q in r['orders']]
        shots=sum(q['release']['first_shot']==1 for q in flat)
        observed=sum(q['release']['first_shot'] is not None for q in flat)
        counts=Counter(len(x['orders']) for x in opps)
        opprows.append(f"| {names[name]} | {len(opps)} | {len(flat)} | {shots}/{observed} | "+'、'.join(f'{k}次×{n}局' for k,n in sorted(counts.items()))+' |')
    all_calls='\n'.join(opprows)
    xx=data['proxy']['X_four_unit_vs_archive_no_colossus']['stats'];proxy=data['proxy']['full_blend_reexecution']
    x=stats['X_each_choice']['all'];v=stats['V_first_choice']['all'];d=dev['groups']['all']
    cases=[]
    for key,ids in [('V_first_choice',[24,26]),('V_each_vs_first',[20,41]),('X_each_choice',[5,15])]:
        sub={r['scene']:r for r in data['paired'][key]}
        for i in ids:
            r=sub[i];a=r['actors'][0];before=a['control'];after=a['branch']
            cases.append(f"| {names[key]} | {r['seed']} | {r['first_step']}/{a['actor']} | {before['cooldown']} → {after['cooldown']} | {r['before']} → {r['after']} |")
    examples='\n'.join(cases)
    text=f"""# 神族追猎者首次站停的开发轨迹核验

V 中允许全队只改一条指令，在共同前缀首次分岔后，追猎者下一拍开火由 {v['next_old_shots']} 增至 {v['next_new_shots']} 次，共 {v['observed_next_actor_pairs']} 对可观察。整局为 {v['base_wins']} → {v['new_wins']}/{v['n']}。X 无巨像的逐人版本，首拍开火由 {x['next_old_shots']} 增至 {x['next_new_shots']} 次，整局 {x['base_wins']} → {x['new_wins']}/{x['n']}，双侧精确配对检验 p={x['exact_p']:.3g}。[逐局冷却序列与配对](trajectory_results.json)

## 执行与识别

冻结模型的四个叶子里，只有追猎者（74）原本要移动这一叶选择停止。狂热者不进入选择器，巨像及原本要开火的追猎者均保留指令。还须当拍至少一个可见目标在原生射程内、武器冷却不超过 8 游戏循环。首次指初次满足全部条件且确实从移动改为停止。原本的移动指令与是否有合法攻击按钮是两件事。全队版整局最多改变一个单位的一条指令，逐人版每名追猎者整局最多一次，允许同拍多人改变。[冻结参数](../choice_model.json) · [动作实现](../choice_model.py)

每对均核对回执、回放与轨迹哈希、同一地图种子、初始状态和首分岔之前每拍的状态摘要、全队单位、可见敌人及掩码。直接比较两条实际动作向量，核验分岔演员均为追猎者、原本选 2–5 的移动、实际发出 1 的停止。开火按本单位原生武器冷却超过正常八循环衰减后的值识别。表中四拍只纳入两支该单位均有完整四个后继决策间隔的样本。冷却记录只确认开火，命中对象和实际伤害需另行归因。敌人均不可见时，旧的 tactic.base 可能残留，核验时排除了这种情况。[复核运算](audit.py)

| 比较 | 阵容 | 对局数 | 首次改动局 / 当拍追猎者人次 | 下一拍开火 | 完整四拍开火（人次） | 整局胜数 | 翻胜 / 丢胜 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
{records}

“每人一次对全队一次”以已经允许全队首次站停为对照，首分岔属于额外追猎者的一次站停。两种方案对局开始时都获得的首发机会不重复记在这一比较中。全队一次的整局差异可归因于一次改令及由它引起的后续反应。逐人版本的胜负还包含晚些拍的其他人站停，同拍多人分岔也无法单独分账。V 的 96 个开局中有 95 个含追猎者；X 只对 68 个无巨像且含追猎者的预定开局运行该干预，59 个有巨像开局缺少该技能的配对证据。

## 每个追猎者的实际用量

下表还包括共同分岔之后在两支已不同的状态上发生的干预，下一拍开火只作执行记录。

| 方案 | 对局数 | 实际站停人次 | 下一拍开火 / 可观察 | 每局次数分布 |
| --- | ---: | ---: | ---: | --- |
{all_calls}

## 无巨像的精确对照

blend 先使用 archive 输出，再调用 stance.choose 调整巨像。任一拍无存活巨像时，后者直接返回收到的动作对象。X 的无巨像阵容整局都满足此条件。把每一拍真实 archive 子控制器输出注入完整的 blend.TeamPolicy.act，V 无巨像 {proxy['V']['episodes']} 局、{proxy['V']['recorded_steps']} 拍，X 无巨像 {proxy['X']['episodes']} 局、{proxy['X']['recorded_steps']} 拍，全部原样返回。X 另有 1 局无巨像也无追猎者，未纳入 68 个配对开局。four_unit 在这 {xx['n']} 局中有 {xx.get('different_games',0)} 局与 archive 实际动作不同，胜数 {xx['base_wins']} 对 {xx['new_wins']}，不可混作同一对照。[组合调用](../blend.py) · [无巨像早退](../stance.py)

## 开火与整局结局不同的实例

| 比较 | 开局种子 | 首分岔拍/演员 | 两支本单位五帧原生冷却（从分岔当拍开始） | 整局 |
| --- | ---: | --- | --- | --- |
{examples}

D 上另核验了较早的 edge_natural 对 four_unit 的 72 个原生开局，筛出两支首次恰好只改一名追猎者、确在射程、冷却不超过 8、从移动改停的 {d['n']} 个开局。次拍开火 {d['next_old_shots']} → {d['next_new_shots']}，当时均无合法攻击按钮，整局 {d['base_wins']} → {d['new_wins']}。旧候选之后仍可能改其他指令。这些筛选出的局面是开发机制诊断。冻结模型记录的“67 场、效应 0.1077”来自混合历史开发数据，以结局和局部交换的加权分数训练，无法解读成胜率提升 10.77 个百分点。[D 同前缀明细](D_mechanism.json) · [训练器](../fit_choice_model.py) · [既有按场分折记录](../choice_cross_validation.json)

后续可比较“站停只把下一拍本已能打的一枪提前”与“原策略四拍都没能出手”这两类局面，记录提前开火的受益者和为此承受的伤害。若要归因逐人版后续某一名队友的站停，应在该版本的同一决策前缀只允许或取消该名队友的这一条命令。
"""
    (DEST/'追猎者首次站停核验.md').write_text(text)
if __name__=='__main__':main()
