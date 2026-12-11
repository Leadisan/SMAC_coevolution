"""Render the common multi-seed study report only when both independent panels of all three races have completed."""
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def rpath(s):return HERE/s
def rates(z):return '、'.join(str(x['candidate'].get('win',0)) for x in z['blocks'].values())
def main():
  specs=[
    ('神族','第一轮','protoss_protected_quorum_271300000.json'),
    ('神族','第二轮','protoss_cost_team_271310000.json'),
    ('人族','第一轮','terran_enroll_roster1_271200000.json'),
    ('人族','第二轮','terran_join_line_271210000.json'),
    ('虫族','第一轮','zerg_formal_r1_271100000.json'),
    ('虫族','第二轮','zerg_formal_r2_271110000.json')]
  seen={v for _,_,v in specs}
  allfiles=sorted((HERE/'audited').glob('*.json'))
  for p in allfiles:
    if p.name in seen or '_vs_' in p.stem:continue
    d=read(p)
    if 'overall' in d and d.get('race') in ('protoss','terran','zerg'):
      label={'protoss':'神族','terran':'人族','zerg':'虫族'}[d['race']]
      specs.append((label,'新增确认',p.name))
  data=[];lines=[]
  for race,num,f in specs:
    v=read(HERE/'audited'/f);data.append(v);t=v['overall']
    baseline=t['reference'].get('win',0);proposed=t['candidate'].get('win',0)
    a,b=[x*100 for x in t['wilson95']]
    lines.append(f"| {race} | [{num}](audited/{f}) | {baseline} → {proposed} | {rates(v)} | {t['rate']*100:.1f}%（{a:.1f}%–{b:.1f}%） | {t['gains']} / {t['losses']} | {t['exact_p']:.3g} |")
  p2=data[1]['overall'];t2=data[3]['overall'];z2=data[5]['overall']
  thresholds={r:max((d['overall']['rate'] for d in data if d['race']==r),default=0) for r in ('protoss','terran','zerg')}
  names={'protoss':'神族','terran':'人族','zerg':'虫族'}
  hits=[names[r] for r,w in thresholds.items() if w>=({'zerg':.8}.get(r,.9))]
  lead='达到预设门槛的种族为'+ '、'.join(hits)+'。' if hits else '本轮各冻结版本在独立三组开局的合并胜率均未达到预设门槛。'
  details=[]
  for race,ref,second,seed in [('protoss','protected_quorum','cost_team',271310000),('terran','enroll_roster1','join_line',271210000)]:
    f=f'{race}_{second}_{seed}_vs_{ref}.json';v=read(HERE/'audited'/f)['overall']
    details.append(f"{names[race]}首轮→第二轮为 {v['reference'].get('win',0)}→{v['candidate'].get('win',0)} 胜（挽回 {v['gains']}、丢 {v['losses']}）。[同场审计](audited/{f})")
  body=f"""# 三族 5v5 多种子训练与独立复测

{lead}第二轮神族 {p2['candidate'].get('win',0)}/300，人族 {t2['candidate'].get('win',0)}/300，虫族 {z2['candidate'].get('win',0)}/300。神族和人族的目标是至少 270/300，虫族至少 240/300。

六个正式面板合计 1,800 个不同开局、4,200 场原生完整比赛。每轮每族各用三组互不重叠的 100 个随机开局，难度 7。两个版本使用逐局相同的种子、阵容、位置和初始状态，回放和动作轨迹均核验哈希。平局计入分母。每轮单独冻结候选，正式开局的轨迹和胜负均不进入训练。下表的三个数也是各组的百分比。区间为候选胜率的 Wilson 95% 区间，p 为以完整对局为单位的双侧配对精确检验。[实验协议](protocol.json) · [种子与开局排重](audited/partitions.json)

| 种族 | 独立场景 | 原部署胜局 → 本轮候选胜局 / 300 | 三个种子组的候选胜局 / 100 | 合并胜率（95% 区间） | 挽回 / 丢胜 | 配对 p |
|---|---|---:|---|---|---:|---:|
{chr(10).join(lines)}

第二轮同时复测了首轮部署。{details[0]} {details[1]}

## 三个问题的实证结果

**神族，如何决定改谁、改几拍。** 272300009 的第一拍只把一只追猎者的北移改为 Stop，整局负→胜，允许其他人也照做则平。头四拍受益者的开火和全队换血相同。260301015 分开第 11、12、13、14 拍复演，第 12 拍枚举三名队员改令的全部八种组合，只有追猎者 u3 从停驻改为向东接敌的四种组合取胜，其余四种均负。原先三人同时变动作，真正必要的是其中一名的接敌位置。受护者退至支援侧的 28 组开发对局中，原时机“退一拍／持续退”各赢 13／16 局，新时机各赢 13／18 局。时机与执行时长的交互估计为 +7.1 个百分点，95% 区间 −7.1 至 +25.0，仍不能据此认定底层进步带来了普遍调度收益。第二轮相对首轮有 140/300 局真正改动作，其中首次分岔是双兵残局的 94 局为 2 救 1 丢，首次是孤立目标的 43 局为 1 救 0 丢。[动作核验](protoss/reports/paired_trace_digest.json) · [三人八种动作组合](protoss/reports/three_unit_single_beat.json) · [时机与执行器交叉对照](protoss/reports/timing_executor_factorial.json) · [神族正式结果](protoss/正式结果.md)

**人族，谁应当在受压时保持开火。** 在 272200015 给健康、能手动攻击的掠夺者保住一拍，八拍全队从 2 发增到 5 发、己损 12→6，负→胜。把同样做法给无掩护且原路线可脱离的 27/45 血陆战队员，会丢掉原来的胜局。三人以上阵容的持续支援首发比只改一次更有机会保胜。单兵 17 个真实残局的实际开火从 21 增到 39，胜局却从 5 降为 4；30 个双兵残局从 104 增到 119 发，仍是 19 胜。第一轮新增的净 8 胜全部出现在分散出生且带医疗机的组（46→54/68）。第二轮后继续学习启动时机，三个拟合种子在另留的 96 个开发开局分别赢 83、83、84 局，多数票为 83 胜，而第二轮部署为 87 胜。不设门槛的三拍搭档为 81 胜，使用原部署胜算给共同射程加门槛则为 87 胜（挽回 3、丢掉 3）。没有进入第三次正式复测。[独立开发复核](terran/R5_contact_fit_confirmation.json)[人族训练与原生对照](terran/人族新一轮训练与复测.md) · [第一轮分层](audited/terran_composition.json)

**虫族，需要区分提前清掉威胁与保留下次开火。** 271010032 第 8 拍，三只刺蛇原本都打 54.94 血的敌刺蛇。只改 u4 转打 11.39 血的贴身跳虫，下一拍敌跳虫生命变为 0 且整局负→胜；只改 u3 则敌人仍有 11.53 血，整局仍负。271010024 的敌跳虫在两条分支都已死亡，差异出在 u2 新分支下一拍仍可开火。正式第一轮改动了 288/300 局，挽回 29 局、损失 30 局；第二轮只有 4/300 局真正改令，胜负全部相同。在触发的四局中仅两局原本未胜；即使两局都能挽回，整批也至多增加 2 胜，而从原部署的 176 胜达到 80% 需要净增 64 胜。后续测试把射程边缘的刺蛇绑在同一目标上最多四拍，两批新开发开局分别 28→28/48、27→29/48。该行为有两个可复现的翻胜例，未在两批都获得净增胜局，第三套正式开局未启用。[后续资格复测](zerg/third_candidate_gate_audit.json) 开发局中，主动制造局部优势、反复引动全队、根据一拍伤害预测选目标，以及只让一个支援者追上受压者，都留下了反例。[虫族训练与技能合同入口](zerg/虫族训练报告.md) · [两局原生生命与武器状态](zerg/witness_native_health.json) · [补充专项与开发对照](swarm/专项训练结果.md)

## 本轮保留的部署

神族保留 `giant_cover_switch`，人族后续以 `join_line` 作为研究对照，虫族保留 `forecast`。人族新版本在第二面板净增 5 胜，配对不确定性仍包含零；将它留作继续开发的起点。神族的孤立目标接敌位置和虫族的单刺蛇收尾，保留作可从游戏开局复演的专项技能。[冻结代码、依赖哈希与成绩](冻结部署清单.json)

## 训练方法及复现边界

- 上层根据开发轨迹提出带角色、时机和退出条件的改动。下层拟合动作与开火、血量变化、角色目标和后续开火机会，再把实际的改令覆盖、挽回和丢胜返回给上层。选靶、持续几拍、是否让其他单位接手都可以单独从开局复演。神族多个触发树、人族队形／火力路由、虫族释放预测与专项模型分别用了多组本地拟合种子。表中每 100 局对应独立场景组；它们测试的是同一已冻结部署。
- 初始快照能够复现旧策略的续局，改动作后的八拍换血与最终胜负仍可能漂移。虫族第二轮对照只用从原始开局重建的替代动作标签。第一轮的完整原生回放预测器没有使用快照标签。[替代动作复核](zerg/branch_fresh_parity.json) · [第二轮训练](zerg/clean_training.json)
- GLM-5.3 实际完成两次开发轨迹反馈，共计输入 678、输出 1,435，合计 2,113 tokens。第三次请求返回服务端 429／1310，提示额度于 2026-11-23 10:07:45 恢复；后续迭代在本地完成。API 更新的是上下文建议，部署与专项训练参数由本地训练更新。已为下一次模型反馈整理核对过的案例。[调用记录](model/usage_summary.json) · [下次开发提示](model/下一次开发轨迹反馈.md)
"""
  (HERE/'三族多种子训练结果.md').write_text(body)
if __name__=='__main__':main()
