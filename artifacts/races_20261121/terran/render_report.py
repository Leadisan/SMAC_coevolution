"""Materialize the final Chinese report only after all specified paired confirms are verified."""
from summary import P,rows
import json
def obj(name):return json.loads((P/name).read_text())
def pct(x):return f'{100*x:.1f}%'
def fmt(st,arm):
    v=obj(f'{st}_{arm}_vs_base.json')['stats']['all'];n=v['n']
    return f"| {st} | {arm} | {v['base_wins']}/{n} | **{v['new_wins']}/{n}（{pct(v['win_rate'])}）** | {v['gain']} / {v['lost']} | {pct(v['wilson95'][0])}–{pct(v['wilson95'][1])} |"
if __name__=='__main__':
    runs=[('H1','gate'),('H2','protect'),('H3','champ')];table='\n'.join(fmt(*r) for r in runs)
    final=obj('H3_champ_vs_base.json')['stats'];s=final['all']
    errors=sum(v['errors'] for st,arm in runs for a in [arm,'base'] for v in rows(st,a).values())
    status='超过' if s['win_rate']>.85 else '未超过'
    bound='也超过' if s['wilson95'][0]>.85 else '仍低于'
    strata='\n'.join(f"| {k} | {v['base_wins']}/{v['n']} | {v['new_wins']}/{v['n']} | {v['gain']} / {v['lost']} |" for k,v in final.items() if k!='all')
    ends=obj('D2_endgame_64.json')
    endrows=[]
    for a in ('solo','pair'):
        d=ends[a]['stats'];w=ends[a]['observed'];endrows.append(f"| {'单兵' if a=='solo' else '双兵'} | {w['eligible']} / {d['changed']} | {d['base_wins']} → {d['new_wins']} | {w['base_own_shots_from_cooldown']} → {w['new_own_shots_from_cooldown']} | {w['base_own_loss']:.0f} → {w['new_own_loss']:.0f} | {w['base_visible_enemy_loss']:.0f} → {w['new_visible_enemy_loss']:.0f} |")
    endtable='\n'.join(endrows)
    report=f"""# SMACv2 人族 5v5 训练与配对复测

最终冻结四叶调度的独立结果为 **{s['new_wins']}/300（{pct(s['win_rate'])}）**，点估计{status} 85%，95% Wilson 下界{bound} 85%。同一 300 个开局下原始人族控制器赢 {s['base_wins']} 局；{s['gain']} 局由非胜转成胜利，{s['lost']} 局由胜转成非胜。执行文件见 [champ.py](champ.py)，参数与叶子见 [champ_model.json](champ_model.json)，技能调用约定见 [人族技能合同](人族技能合同.md)。

## 独立整局确认

| 清单 | 冻结执行器 | 原人族控制器 | 新执行器胜局 | 翻胜 / 丢胜 | 新胜率 95% Wilson 区间 |
| --- | --- | ---: | ---: | ---: | --- |
{table}

H1、H2、H3 分别使用 260200000、260210000、260220000 起的 300 个预生成开局，清单互不重叠。每个版本在自己的确认清单上配同一原始控制器；三行的百分比不可直接相减作迭代增益。同前缀审计核验初始状态、双方可见状态、计时、合法动作掩码、首个分岔和两支所有回放及轨迹 SHA256。六组共 1800 局的原生观察命令错误记录为 {errors} 条。平局与超时进入分母。[H1](H1_gate_vs_base.json) · [H2](H2_protect_vs_base.json) · [H3](H3_champ_vs_base.json) · [最终锁定](H3_lock.json)

| H3 开局 | 原方案胜局 | 新方案胜局 | 翻胜 / 丢胜 |
| --- | ---: | ---: | ---: |
{strata}

## 训练过程与关键动作

1. 原生 SC2 4.10.0，难度 7，8 游戏循环决策一次，200 决策步上限。5 个位置按陆战队、掠夺者、医疗机 45%/45%/10% 抽样，双方原生单位阵容对称；不允许抽出全队均医疗机。原控制器是原仓库 Terran profile 中的 balanced adaptive_focus_fire。D1 原控制器 10/48，其中集中 10/18、分散 0/30。D2 原控制器 14/64；按布局选择集结/射击规则得到 39/64。GLM 提议的无支援接触暂停及就绪齐射去重合并试验降至 34/64，增胜 1 局却丢 6 局，未采用。[D2 配对](D2_glm_guard_vs_layout.json)
2. 32 场开发录像的敌方真实命令产生 3738 条追击对象训练标签。按整局分为四折，实际选中对象的命中率分别为 80.8%、77.7%、73.6%、72.0%。上线时使用双方公开位置、兵种、血量与可见运动历史。预测谁在追谁，再估算让受威胁者移动能否降低来袭伤害、让支援者覆盖。同一 D3 开发批由 33/44 到 38/44，7 翻胜、2 丢胜。[追击权重](tracker_model.json) · [D3 配对](D3_protect_vs_layout.json)
3. GLM 的低冷却首发和医疗角色绑定做成可执行分支后，D3 从 38/44 到 41/44（4 翻胜、1 丢胜），D4 从 41/56 到 43/56（5 翻胜、3 丢胜）。D4 仅分散 29 局，进一步调整未接敌支援者的拦截位置，由 23 胜升至 26 胜（6 翻胜、3 丢胜）。集中开局把追击预测提供给走位，20/27 升至 24/27（5 翻胜、1 丢胜）。[实际动作及反例](mechanism_examples.json)
4. D4 种子 260130015，两支前缀一致，第 2 拍改变陆战队 u0 和掠夺者 u4 的移动方向，后 8 拍己方总掉血由 67 到 10，观测到的敌方掉血由 50 到 67，两支均有 9 次己方冷却重置，最终负转胜。260130042 则从第 24 拍开始移动改停，八拍可见敌损由 67 到 81.5，己损也从 63.1 到 71.6，最终胜转负。260130008 的支援者提前接敌从 2 次开火增加到 5 次仍丢胜。训练按全局胜负选择分支。
5. 四叶只看开局己方最大间距与有无医疗机。集中无医走追击风险保护，分散无医走支援截击，有医疗机时保留首发和治疗绑定。最终叶子在 D3 为 42/44、D4 为 51/56；交换两个开发批，训练于另一批再回测，分别为 42/44、47/56。GLM 提出上下文建议，实际拟合的是本地追击预测参数和基于整局结果的调度选择。[拟合与逐叶对照](champ_model.json)

## 单兵与双兵残局

从相同控制器重演 64 个完整开发开局，直到本方剩恰好一名或两名地面射手且有可见敌军才允许变更。表中局部指标为两支首个动作分岔后最多八个实测决策间隔的合计。己方死亡计入己损，可见敌损限相邻两帧都能看到的同一敌人，开火按己方冷却重置推断。时间窗末端采样与治疗会影响这些统计。计数分别来自两项对照，不能相加。[分歧逐局记录](D2_endgame_64.json)

| 专项 | 有机会局 / 首次改动作局 | 整局胜数（共 64 局） | 己方开火 | 己方掉血 | 可连续追踪敌人掉血 |
| --- | ---: | ---: | ---: | ---: | ---: |
{endtable}

另行用健康医疗机短时前出吸引敌方陆战队注意，并要求仍能返回治疗范围。D3 中有医疗机且有陆战队的 13 个配对开局，由 12 胜降至 11 胜，D4 的 20 个配对开局两支均 17 胜。没有采用这项主动轮换承伤。[D3 配对](D3_med_screen_vs_salvo.json) · [D4 配对](D4_med_screen_vs_salvo.json)

首发、合法备选目标、双兵无法同时接敌时的次靶与轮换均已实现。最终执行器中采用哪些能力由独立整局复测决定。保留所有录像、轨迹与各自种子，可从 [运行入口](run.py) 的 `run((split, arm, index))` 调用指定开局。
"""
    (P/'人族训练与配对复测.md').write_text(report)
