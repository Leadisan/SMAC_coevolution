from pathlib import Path
from math import comb,sqrt
import random
from runner import HERE,native,BASE

def wilson(k,n):
    z=1.95996398454;p=k/n;den=1+z*z/n;mid=(p+z*z/(2*n))/den;half=z/den*sqrt(p*(1-p)/n+z*z/(4*n*n))
    return mid-half,mid+half

def paired_sign(g,l):
    return min(1.,2*sum(comb(g+l,k) for k in range(min(g,l)+1))/2**(g+l))
def result():
    p=native.read(HERE/'native_audit.json');test=native.read(HERE/'confirmation_audit.json')
    development=native.read(HERE/'development_pairs.json');fit=native.read(HERE/'tree_training.json');study=native.read(HERE/'development_surgery.json')
    z=test['pooled']['combined'];rate=z['win']/z['n'];ci=wilson(z['win'],z['n']);delta=100*(z['win']-z['base'])/z['n']
    d=[int(r['new']=='win')-int(r['old']=='win') for r in test['cases']['combined']]
    rs=random.Random(31); samples=sorted(sum(rs.choices(d,k=len(d)))/len(d)*100 for _ in range(10000));diff_ci=[samples[250],samples[9749]]
    parts=[
    '# 神族 5v5 · 新技能探索与已有技能调用树','',
    '## 从哪条轨迹提出新技能','',
    '受压单位仍在开火时，后排队员可能暂时够不到同一目标。如果等前排离位才指定接替者，中间会出现射程空档。本轮让一名不必立刻向其他目标开火的远程队友提前补位，绑定前排与可见敌人。最多持续四拍，已出手、角色丢失或期限到达即交回。候选只用行动前的公开位置、血盾、己方冷却与合法命令。','',
    '在相同的 24 个开发开局中，旧库和直接补位各赢 20 局，带保护条件的补位赢 21 局。两种补位都实际改动了 13 局。保护条件加大进入敌方射程的代价，还允许支援者在途中保住自己的另一发。','',
    '开发种子 272300009 的第 6 拍最能说明问题。两种方案都让追猎者 u4 从向西改为向东，直接补位绑定 u1 和 e2，受保护的版本绑定 u3 和 e1。前者在接下来四拍多打了一发却仍负，后者四拍内没有多打一发、终局获胜。下表再把首拍与后续动作分开，只使用开发开局。','',
    '| 开发种子 | 原库 | 只改首拍 | 略过首拍，保留后续 | 完整受保护补位 |','|---|---|---|---|---|']
    names={'loss':'负','draw':'平','win':'胜'}
    for r in study:
        parts.append('| '+' | '.join([str(r['raw']['seed']),names[r['raw']['old']],names[r['first_only']['new']],names[r['omit_first']['new']],names[r['guarded']['new']]])+' |')
    bound=native.read(HERE/'binding_factorial.json')
    parts+=['','### 保持同一执行者，只换支援对象和敌靶','','这组开发消融固定同一决策前缀、后排执行者、启动时机、最多四拍的时长和走位规则，仅更换绑定的前排与可见敌人。前排自己的原命令始终照常执行。','',
    '| 开发种子 / 步 | 后排执行者 | 指定支援谁 | 指定敌靶 | 前排当前可打 / 正在点该敌 | 首次实际改令 | 终局 |','|---|---|---|---|---|---|---|']
    for case in bound:
        for r in case['variants'].values():
            b=r['binding'];hint=case['case'];actors=r.get('changed_units',[]);cmd='与原库全程同动作'
            if actors:
                u=actors[0];i=int(u[1:]);cmd=f"第 {r['first_step']} 拍 {u} {r['first_orders'][0][i]}→{r['first_orders'][1][i]}"
            parts.append(f"| {hint['seed']} / {hint['step']} | {b['helper']} | {b['front']} | {b['target']} | {'可' if b['lead_can_fire'] else '不可'} / {'是' if b['lead_points'] else '否'} | {cmd} | {names[r['new']]} |")
    parts+=['','表中 2、3、4、5 分别为北、南、东、西，6 加敌方编号为攻击命令。在 272300009，选 e1 的两格调整了后排动作且均胜，选 e2 的两格保留原库命令、均负。其中 u1 当拍够不到 e1，无法计作实际同靶接替。只改受保护版的首拍、或略过首拍继续后续，两者都能把同局转胜。两种最初方案还同时改变了走位风险代价，因此不能单凭它们的终局把收益归给换了队友。第二局按行动前可达性选取，四种绑定都具备前排攻击资格；后排 u0 首拍都向南，下一拍随敌靶不同出现向北或向南，四局都胜，四拍内均开一发、全队余血盾均为455。']
    parts += ['', '反例来自开发种子 272300021 的第 11 拍。前排 u0 仍打 e4，替补追猎者 u3 被安排从打 e2 改为向北补位。接下来四拍 u3 在两支都开了一发，但全队余血盾由 791 降至 776，两局都胜。受压队友存在，并不足以保证此时抽调替补划算。', '', '## 哪些机会值得调用已有技能','',
    '浅树在原库与两个已有执行方案首次真正给出不同命令时选择。一个方案负责受压接替或追猎者加入原目标齐射，另一个再加入单兵、双兵接战与多人收尾。每个方案每局最多申请一次，关系特征从拟改变动作的友军、可见敌人及本拍备选命令计算。敌方目标能从攻击命令识别时使用该目标；只涉及移动时，优先取原攻击目标，其次取最近可见敌人作距离代理。树挑选现有方案提出的单位与目标，不直接产生任意成员分配。','',
    '拟合使用 40 个开发开局的 47 个有真实命令分歧的配对样本，另留 40 个开发分歧作复查。深度二的树要求至少四名敌人可见，拟干预单位与目标的间距大于自身实际射程内侧 1.579 个游戏距离单位。两条都满足才采纳。训练集被采纳的 18 项方案分支有 7 次翻胜、0 次丢胜，开发复查中 14 项有 2 次翻胜、1 次丢胜。两个方案可来自同一局，计数对应整支方案。开发种子 272301001 第 7 拍有 5 敌可见，u4 与参考敌人 e2 的射程余量是 1.899，树拒绝两个各自能扭转该局的方案。相反，260308012 第 11 拍的 5 敌局里，树允许 u3 对追兵 e2 立即启动接替，帮手 u2 距离 u3 约 10.11，此改动由胜转负。下轮应考察帮手真实到位耗时及原单位是否已有合法输出。','',
    '## 冻结后的原生对照','',
    '| 24 个配对开局 | 基线胜局 | 本臂胜局 | 翻胜 / 丢胜 | 真正改令的局数 | 新技能启动局数 | 树接受调用的局数 |','|---|---:|---:|---:|---:|---:|---:|']
    for name,label in [('initiative','单加预先补位'),('dispatch','只使用调用树'),('combined','调用树配预先补位')]:
        x=p['pooled'][name];parts.append(f"| {label} | {x['base']} | {x['win']} | {x['gain']} / {x['loss']} | {x['changed']} | {x['handoff_trigger']} | {x['tree_accept']} |")
    parts+=['','在打开上述小批次结果前，再预登记 300 个不同开局，固定比较原库与同一组合。每批各 100 局，三组种子独立，双方逐局使用相同的初态、种族构成和敌方电脑。平局计入分母。','',
    '| 首个种子 | 原库胜局 | 组合胜局 | 翻胜 / 丢胜 | 真正改令 | 预先补位启动 | 树接受调用 |','|---|---:|---:|---:|---:|---:|---:|']
    for i,(s,group) in enumerate(test['groups'].items()):
        x=group['combined'];parts.append(f"| {283300000+i*1000} | {x['base']} | {x['win']} | {x['gain']} / {x['loss']} | {x['changed']} | {x['handoff_trigger']} | {x['tree_accept']} |")
    local=native.read(HERE/'local_confirm.json'); left=local['counts']['original'];right=local['counts']['candidate']
    parts += ['',f"300 个开局合计，原库 **{z['base']}/300**，组合 **{z['win']}/300（{100*rate:.1f}%）**，候选胜率的 Wilson 95% 区间为 {100*ci[0]:.1f}% 至 {100*ci[1]:.1f}%。组合相对原库变化 {delta:+.2f} 个百分点，配对重采样 95% 区间为 {diff_ci[0]:+.2f} 至 {diff_ci[1]:+.2f} 个百分点。挽回 {z['gain']} 局、丢掉 {z['loss']} 局，双侧配对精确检验 p={paired_sign(z['gain'],z['loss']):.3f}。以 270/300 为 90% 目标。",'',
    '基线的小批次对局在候选冻结前预先生成并封存，仅开发数据用于确定方案和树。每个试验均从原开局创建，重新初始化技能和控制器；复用游戏进程的两个开发对局已逐拍重演一致。完整结果核验了种子、初始状态、分歧前全部状态及联合动作、轨迹与原生回放校验值。']
    parts+=['','## 新技能是否真的接上火力','',f"组合在 {local['total']} 局触发了预先补位。其中 {local['matched']} 局的补位首拍与独立基线仍有完全相同的状态和此前联合动作。固定同一位前排、替补和敌靶，在后四拍以内比较，替补发生实际首拍位移的局数为 {left['moved_first']}→{right['moved_first']}，进入绑定敌人的几何武器范围为 {left['reached']}→{right['reached']}，自身至少一次武器释放为 {left['fired']}→{right['fired']}，向绑定敌人下攻击命令并在下一帧观察到武器释放为 {left['pointed_and_fired']}→{right['pointed_and_fired']}。自动索敌或最后一拍无法辨识命中的情况不能归入最后一项。前排活到该窗末为 {left['front_survived']}→{right['front_survived']}。这些都是局部行为读数，完整胜局另行比较。"]
    stability=native.read(HERE/'tree_seed_stability.json')
    parts+=['','## 调用树的训练种子稳定性','','给原有 40 个开发训练开局逐局有放回重采样三次，沿用原特征、最小叶节点支持量和深度上限。三个版本都保留“至少四个可见敌人”，都舍弃了原树的射程余量阈值。在另外 33 个开发开局的 40 个真实方案分歧中，三棵树各采纳 26 项，5 次翻胜、2 次丢胜。原树采纳 14 项，2 次翻胜、1 次丢胜。严格取两种候选都跑完的 19 个开局，按真实首次分歧的时间顺序重建选择，原树对应 10/19 胜，三棵重采样树均为 12/19，分别救回 2 局，没有丢胜。这是开发复查，正式 300 局仍使用原冻结树。']
    (HERE/'本轮神族双线结果.md').write_text('\n'.join(parts)+'\n')
    native.write(HERE/'metrics.json',dict(wilson95=list(ci),paired_difference_bootstrap95_points=diff_ci,paired_sign_p=paired_sign(z['gain'],z['loss']),difference_points=delta))
if __name__=='__main__':result()
