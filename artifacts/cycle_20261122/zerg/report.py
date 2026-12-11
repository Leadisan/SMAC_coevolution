from data import *
def pairrow(s,arms):
    vals=[]
    for a in arms:
        q=st(s,'forecast',a);vals.append(f"{q['old']} → {q['win']} / {q['n']}（+{q['gain']} / −{q['loss']}）" if q['n'] else "尚无配对回执")
    return vals
def build():
    rr=[read(D/'confirm_formal_r1_audit.json'),read(D/'confirm2_formal_r2_audit.json')];r1,r2=rr
    sel=read(D/'freeze_second.json');pred=read(D/'release_reconstruction.json');fresh=read(D/'clean_training.json');recheck=read(D/'branch_fresh_parity.json');diag=read(D/'development_diagnosis.json');packs=read(D/'second_pack_parity.json')
    def pct(v):return f'{100*v:.1f}%'
    def ci(q):return '–'.join(pct(x) for x in q)
    passes=all(z['new']>80 for z in r2['panels']); lines=['# 虫族 5v5 训练与独立复测','',f"第一轮齐射策略在独立场景中获 {r1['total']['new']}/300 胜，第二轮冻结的 `{sel['selected']}` 在另一套独立场景中获 {r2['total']['new']}/300 胜。两轮原规则在各自面板分别为 {r1['total']['old']}/300 和 {r2['total']['old']}/300。第二轮"+('在三个种子段均超过 80%。' if passes else '未能在三个种子段均超过 80%。'),'','## 从独立完整对局看胜率','','| 轮次 | 初始种子 | 旧策略 | 候选 | 非胜转胜 | 胜转非胜 | 候选胜率的 95% 区间 |','| --- | --- | ---: | ---: | ---: | ---: | --- |']
    for j,rec in enumerate(rr,1):
        for q in rec['panels']+[rec['total']]:
            lines.append(f"| R{j} | {q.get('seed','合并')} | {q['old']}/{q['n']} | {q['new']}/{q['n']} | {q['gain']} | {q['loss']} | {ci(q['new_wilson95'])} |")
    lines+=['',f"配对两侧精确检验 R1 为 p={r1['total']['p_difference_2s']:.4f}，R2 为 p={r2['total']['p_difference_2s']:.4f}。R1 在 288/300 局实际改令，救回 29 局也丢了 30 局。R2 仅 4/300 局实际改令，296 局整条动作轨迹相同。那 4 局中只有两局原来是负局，因此固定相同的触发开局，即使救回这两局，也只增加 0.67 个百分点。两轮均保留原部署。平局计入分母。两轮场景独立，跨轮比较采用各自同场的冻结 `forecast` 对照。每轮验过 300 对场景指纹、初态与分岔前公开轨迹，另验两臂 600 个游戏回放和 600 个动作轨迹的文件哈希。[第一轮审计](confirm_formal_r1_audit.json) · [第二轮审计](confirm2_formal_r2_audit.json)",'','## 学到了哪些具体行为','',f"**第一轮检验预估齐射。** 用 {len(pred['training_results']):,} 场完整开发游戏中的 191,797 条去重决策记录预测下一拍是否实际开火。只对行动前后均存活的跳虫与刺蛇打标签。61 个留出开局的 25,236 个冷却不超过 8 循环的样本中，三个训练种子准确率为 96.99%–97.17%，同数据的射程、就绪和停留规则为 78.68%。三个权重均已按记录的训练清单重训且逐元素一致。开发预测器与冻结部署副本在 4 场完整开发游戏、115 拍的动作及内部决策日志一致。[逐条件预测误差和数据清单](release_reconstruction.json) · [冻结副本核对](frozen_pack_parity.json)",'',f"**第二轮先拆出真正改变胜负的动作。** 单拍真实干预数据来自 {fresh['scenarios']} 个独立开发种子、{fresh['prefixes']} 个确认的同前缀状态，共 {fresh['actions']} 项替代动作；每次都从同一初始种子建新原生对局。由此训练了三个 17/43/81 初始化的残局模型。另从可复演的例子定义三种单人收尾规则。公开预登记后，在新的 272110000 开发种子组的前 30 个相同开局选出 `{sel['selected']}` 才打开第二套正式对照。选项包括继续原规则，不确定处可维持原动作。[第二轮训练来源与留出误差](clean_training.json) · [选择协议](second_selection_protocol.json) · [冻结回执](freeze_second.json)",'','| 同一开发前缀的实际干预 | 再建完整对局的结果 |','| --- | --- |','| 271010024，第 9 拍，两只刺蛇。u2 原打敌刺蛇 e0，改为与 u3 一起选择 6.39 血跳虫 e1 | 两支的原生 e1 下一拍生命均为 0。u2 在原支进入 7.3 冷却，改令支仍然就绪。只改这一拍再交回旧规则，终局由负转胜。这个变化涉及后续开火时序，不能归功于多消灭一名敌人。[整局重演](causal/dev/024.json) |','| 271010032，第 8 拍，三只刺蛇原先都打 54.94 血的 e2。将两人转向 11.39 血贴身跳虫 e3 | 只改 u3 仍负；只改 22.84 血、冷却 0.09 的 u4 即胜；改 u3 与 u4 也胜。原生 e3 下一拍在旧策略及只改 u3 时均有 11.53 血，只改 u4 或两人同改时均为 0 血。两个单位同时转火并非此局取胜的必需条件。[分别改变 u3/u4 的整局重演](causal/dev/032.json) |','| 271000008，第 1 拍，全队立即主动接近；271000018，第 23 拍，改一组受压者与接替者 | 前者把原胜局变为负局，八拍团队净血差从 +64.9 变为 −19.1。后者把原平局变为胜局，八拍净血差从 −67.5 收窄至 −55.8。触发区域和角色需共同验证。[第一条原生分支](branches/train/008/001.json) · [第二条原生分支](branches/train/018/023.json) |','','## 开局战术与分兵种技能','',f"在 96 场原策略开发局中，连续三拍只有一至两个可见对手处在几何还击范围、我方更多单位能威胁同一目标的情况出现 46 场，其中 35 胜；其余 50 场中 19 胜。用同开局测试主动换位后，才能判断该指标是否可被转化为策略收益。下表使用相同场景的完整终局。[两局逐拍原生生命核验](witness_native_health.json) · [开发场景与判据](development_diagnosis.json)",'','| 开发比较 | 同场旧策略 → 候选（翻胜/翻丢） |','| --- | --- |']
    for split,a,desc in [('train','corridor_sweep','集中出生，主动向一侧移动以分开到达时间'),('train','relay_relay','分散出生，中途会合与前后接应'),('train','impact_aim','爆虫移动目标着点评分'),('train','graph_lock','估计追击者与支援者的交点'),('blinddev','comb_endrelay','中途会合与初期探索残局树组合'),('qualify','clean_end_17','只用从初态重建的单拍干预训练的残局树')]:
        lines.append(f"| {desc}，{split} | {pairrow(split,[a])[0]} |")
    lines+=['','### 三个训练种子在相同开局上的表现','','| 执行模块和开发组 | 三模型均完成的相同开局 | 原规则胜局 | 权重种子 17 / 43 / 81 的胜局 |','| --- | ---: | ---: | --- |']
    for sp,nm,imax in [('refine','salvo_edge',48),('blinddev','salvo_edge',32),('dev','clean_end',48),('blinddev','clean_end',44)]:
        vals=[get(sp,a) for a in ['forecast',*[nm+'_'+str(i) for i in (17,43,81)]]];ix=set(range(imax)).intersection(*(set(m) for m in vals))
        ws=[sum(m[i]['outcome']=='win' for i in ix) for m in vals];lines.append(f"| {nm}，{sp} | {len(ix)} | {ws[0]} | {ws[1]} / {ws[2]} / {ws[3]} |")
    lines+=['','### 单兵到多人覆盖','','| 决策时己方存活 | 从独立新开局直接复演的可用前缀 |','| --- | ---: |']
    for n in range(1,6):lines.append(f"| {n} | {fresh['counts_by_alive'].get(str(n),0)} |")
    lines+=['','首次更新的三种子模型按开局留出时，对这批稀疏替代动作收益的误差均高于常数均值。因此先将其当竞争候选，与只改变一个兵的规则同时做完整整局对照。']
    lines+=['','| 正式条件分组 | R1 旧 → 新 | R2 旧 → 新 |','| --- | --- | --- |']
    for key,which in [('bane_True','有爆虫'),('bane_False','没有爆虫'),('spread_True','分散出生'),('spread_False','集中出生')]:
        vals=[rec['condition_results'][key] for rec in rr]
        lines.append('| '+which+' | '+' | '.join(f"{q['old']} → {q['new']} / {q['n']}" for q in vals)+' |')
    lines+=['','原生开发复演还比较了一拍、观察实际开火再交回与限四拍的绑定。使用同一刺蛇、同一目标和同一后续规则；不同初态的结果见[持续时长训练](lock_training.json)和[可直接发送的开发反馈](下次GLM开发反馈.md)。']
    lines+=['','## 快照误差和证据边界','',f"原生快照恢复后，即便旧动作能从该处逐拍重演到相同终局，替代动作也会触发引擎内部的不同状态。20 条替代路径从初始种子再跑，19 条胜负一致，只有 4 条八拍血差精确一致。例 271000032 第 17 拍的刺蛇接敌动作在快照中显示胜，真正重建后为负，八拍血差由 +7.74 变为 −14.61。第一轮训练只采用完整原生开发局。第二轮候选的训练已排除全部这些快照标签。早期的混合数据树仅保留探索记录。[全部 20 条逐项对照](branch_fresh_parity.json) · [逐条原生修正](fresh_corrections.py)",'','GLM 提供了使用公开射程、己方冷却与支持角色检查行为的建议。反馈清单还保留了以上两条可证伪的单兵/双兵归因，供后续调用。该轮实际更新的是本地模型及规则。技能模板、持续时间、执行者和退出条件见[虫族技能合同](虫族技能合同.md)。']
    if (D/'third_candidate_gate_audit.json').exists():
        gg=read(D/'third_candidate_gate_audit.json');lines+=['','## 四拍目标绑定的进一步资格复测','','两张从未参与门控拟合的开发面板各 48 局。表中均为原规则胜局 → 候选胜局（翻胜 / 翻丢）。','', '| 候选 | 272120000 开始 | 272130000 开始 |','| --- | --- | --- |']
        for name,blocks in gg['candidate_results'].items():lines.append('| '+name+' | '+' | '.join(f"{g['old']} → {g['win']}（+{g['gain']} / −{g['loss']}）" for g in blocks)+' |')
        lines+=['',('通过预登记门槛的候选为 '+', '.join(gg['passes']) if gg['passes'] else '四个候选均未满足两个分组各有净增且合计至少四次翻胜的预登记门槛，因此保留前两次正式复测。')+' [预登记](third_candidate_qualification.json) · [资格审计](third_candidate_gate_audit.json)']
        if (D/'third_gate_native_changes.json').exists():
            lines+=['','允许绑定一次的边界策略在两组分别有 15/48 和 8/48 局实际改令。第一组没有翻胜。第二组的 272130032 第 22 拍负转胜、272130039 第 22 拍平转胜。允许再次绑定时分别有 18/48 和 11/48 局改令，挽回的是同两个开局。[实际动作变化和完整翻转名单](third_gate_native_changes.json)']
    solo=[read(f) for f in (D/'solo_trials').rglob('*.json')]
    if solo:
        tmp=[]
        for a in ('bind','auto','close'):
            gain=sum((x['trials'][a]['out']=='win') and (x['trials']['original']['out']!='win') for x in solo);loss=sum((x['trials'][a]['out']!='win') and (x['trials']['original']['out']=='win') for x in solo);tmp.append(f"{a} 为 +{gain}/−{loss}")
        lines+=['',f"另从两套开发局抽取 {len(solo)} 个真实单兵残局（最多两个可见对手）。每项改动单独从同一开局重演，最多四拍，然后交回原规则。按翻胜/翻丢计，"+'，'.join(tmp)+'。其中 39 局剩刺蛇、16 局剩跳虫、1 局剩爆虫；旧策略与三种替代各胜 17/56。271020037 第 23 拍自动接敌把负变平。爆虫单兵仅一例，通用效果仍未知。[程序与抽取条件](solo_cases.py) · [该例原生分支](solo_trials/refine/037.json)']
    (D/'虫族训练报告.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':build()
