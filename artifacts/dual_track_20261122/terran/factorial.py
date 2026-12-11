"""Four-arm paired differences with stratification by each preregistered 100-opening block."""
import json
from pathlib import Path
import numpy as np
from audit import HERE,read,write,run
def contrasts():
    run('attribution')
    arr=read(HERE/'attribution_rows.json')
    groups={}
    for r in arr:groups.setdefault(r['split'],{}).setdefault(r['seed'],{})[r['arm']]=(r['outcome']=='win')
    arms=['join_line','relay_guard','target_tree','both_tracks']
    out={};strata={k:np.array([[int(v[m]) for m in arms] for _,v in sorted(values.items())]) for k,values in groups.items()}
    stacks=np.concatenate(list(strata.values()))
    factors={'skill_with_old_tree':[-1,1,0,0],'skill_with_new_tree':[0,0,-1,1],
             'tree_with_old_skill':[-1,0,1,0],'tree_with_new_skill':[0,-1,0,1],
             'interaction_new_minus_old':[1,-1,-1,1]}
    for label,weights in factors.items():
        coef=np.array(weights);row=stacks@coef;gen=np.random.default_rng(261122)
        resampled=np.zeros(20000)
        for group in strata.values():
            u=group@coef
            resampled+=u[gen.integers(0,len(u),size=(20000,len(u)))].sum(axis=1)
        ci=np.quantile(resampled/3,[.025,.975])
        out[label]=dict(net_wins=int(row.sum()),percentage_points=round(100*float(row.mean()),5),paired_stratified_bootstrap95_points=list(ci),
                        histogram={int(x):int((row==x).sum()) for x in set(row.tolist())})
    write('factorial_effects.json',dict(arms=arms,differencing='Each cell is 1 for win; timeout and draws 0. The 20,000 paired resamples draw openings within each of three 100-seed groups with seed 261122.',contrasts=out))
    return out
def append_report():
    import report
    report.main()
    p=HERE/'人族双线训练结果.md';intro=p.read_text().replace('本轮新跑 800 场原生完整游戏，含开发四臂 96 场、独立四臂 96 场、单拍四格 8 场和正式两臂 600 场。','本轮开发四臂 96 场，24 局独立四臂 96 场，单拍四格 8 场，300 局独立四臂 1,200 场，合计 1,400 场。引擎一致性复演另计。')
    a=read(HERE/'attribution_summary.json');effects=read(HERE/'factorial_effects.json')['contrasts']
    frozen=read(HERE/'confirmation_summary.json')
    assert frozen['results']['both_tracks']==a['results']['both_tracks']
    text=['','## 相同 300 个开局的补充四臂归因','',
      '上述 300 局的主要比较预先固定为原部署与组合部署。补充归因沿用这 300 个开局，加跑两个单线方案，所有部署均沿用首次开封前的代码和参数。各列为胜局数。','',
      '| 部署 | 第一组 / 100 | 第二组 / 100 | 第三组 / 100 | 合计 / 300 | 挽回 / 丢胜 | 实际改令局 |','|---|---:|---:|---:|---:|---:|---:|']
    summ=a['results']['both_tracks']
    base=[summ[f'Confirm{i}']['baseline_wins'] for i in [1,2,3]];text.append('| 原部署 | '+' | '.join(map(str,[*base,sum(base)]))+' | — | — |')
    for arm,name in [('relay_guard','只开接火'),('target_tree','只开决策树'),('both_tracks','组合')]:
        ar=a['results'][arm];p0=ar['all'];text.append('| '+name+' | '+' | '.join(str(ar[f'Confirm{i}']['candidate_wins']) for i in [1,2,3])+f" | {p0['candidate_wins']} | {p0['rescued']} / {p0['lost']} | {p0['changed']} |")
    def n(x):return effects[x]['net_wins']
    c=effects['interaction_new_minus_old'];lo,hi=c['paired_stratified_bootstrap95_points']
    text+=['',f"固定原时机，单加接火净变化 {n('skill_with_old_tree'):+d} 胜；固定新时机，接火净变化 {n('skill_with_new_tree'):+d} 胜。固定原技能，触发树净变化 {n('tree_with_old_skill'):+d} 胜；固定新技能，触发树净变化 {n('tree_with_new_skill'):+d} 胜。两层交互为 {c['percentage_points']:+.2f} 个百分点，按整局分层重采样的 95% 区间为 {lo:+.2f} 至 {hi:+.2f} 个百分点。".replace('；','。'),
       '', '训练样本按整局重采样的三个拟合种子在 128 局开发留出中分别接受 12、37、9 个改靶机会，分别多赢 0、1、0 局。这个诊断保留了触发边界对少数训练翻转的敏感性。']
    if effects['interaction_new_minus_old']['histogram']=={0:300} or effects['interaction_new_minus_old']['histogram']=={'0':300}:
        text+=['','本面板 300 局的交互对比逐局都为零，因此经验重采样区间也退化为零宽。全体四种部署的胜负都相同。按独立开局计算，未来一局出现任一胜负分歧的频率，其单侧 95% 精确上界约为 0.99%。']
    text+=['','## 开发失败局的机会覆盖','',
         '仅查看另外 152 个开发开局。20 个未胜局均能观察到首次友军减员。减员前最后一拍，4 局无人能点选敌方地面目标，10 局有合法地面目标但没有两名就绪射手可共同点选同一目标，6 局存在这样的射手。4 个无手动地面目标的开局都仍有原生射程内就绪机会，前两拍都出现过己方武器释放。因此全队无目标时盲目前移会打断既有火力。',
         '', '17 个有完整树备选轨迹的开发未胜局中，14 局整场没有不同的备选命令，1 局在首亡后才首次产生，2 局在首亡前被树拒绝。首亡前仅 1/20 个开发未胜局具备窄接火条件。另立第二轮实验从仅有一个真实射位的窗口入手，给能一步进入共同射程的健康帮手分配具体队友和敌人。']
    p.write_text(intro+'\n'.join(text)+'\n')
if __name__=='__main__':
    contrasts();append_report()
