"""Render human-readable short traces including original files for every example."""
from collections import defaultdict
import os
from diagnostic_cases import HERE,ARCH,read,load,get_rows
from verify_interventions import native_game
from population import tracker
TYPES={4:'巨像',73:'狂热者',74:'追猎者'}
OUT={'win':'胜','loss':'负','draw':'平'}
def action(a):
    return ('已阵亡','停','向北','向南','向东','向西')[a] if a<6 else '攻击 e'+str(a-6)
def links(folder):
    p=os.path.relpath(folder,HERE)
    return f'[逐拍]({p}/trace.jsonl.gz) · [原生回放]({p}/episode.SC2Replay)'
def run():
    rows=get_rows();cases=defaultdict(dict)
    for j in read(HERE/'verified_interventions.json'):cases[j['seed']][j['mode']]=j
    specs=[(283300026,'only','接替走位将原败局救回'),(283300004,'only','提前接替使原胜局落败'),(283300028,'escape','共同败局，受压单位改向'),(283300028,'cover','同一共同败局，队友改打威胁'),(283300012,'only','单拍不足以解释完整候选的胜利')]
    out=['# 神族逐拍对照窗口','','表内位置、血＋盾与冷却都是该拍发令前的我方公开观测。合法攻击目标来自执行器掩码；本拍能否实际开火还取决于冷却、射程和游戏内原生命令。原始回放中的死亡事件包含明确的敌我归属。表内“首亡”均指全场第一名阵亡单位，随后分列我方与敌方首亡拍。','']
    for seed,mode,title in specs:
        ss=cases[seed];j=ss[mode];k=j['step'];aid=j['actor'];idx=int(aid[1:]);a=rows[seed]
        out.extend([f'## {seed} · {title}','',f'第{k}拍，{aid}从「{action(j["old"])}」改为「{action(j["new"])}」。当前分支只有该单位该拍的指令被强制覆盖，下一拍起重跑原部署。','',
                    '| 策略 | 全局 | 我方首亡 | 敌方首亡 | 终局剩余（我∶敌） | 原始证据 |','| --- | --- | --- | --- | --- | --- |'])
        def game(tag,folder,ep):
            ev=tracker(folder/'episode.SC2Replay')
            def first(side):
                v=next((e for e in ev if e['owner']==side),None)
                return (str(v['step'])+' 拍，'+{'Zealot':'狂热者','Stalker':'追猎者','Colossus':'巨像'}[v['kind']]) if v else '无'
            out.append(f'| {tag} | {OUT[ep["outcome"]]} | {first(1)} | {first(2)} | {5-ep["info"]["dead_allies"]}∶{5-ep["info"]["dead_enemies"]} | {links(folder)} |')
        for role,label in [('baseline','冻结原部署'),('both','完整新候选')]:
            path=ARCH/a[role]['result_path'];game(label,path.parent,read(path)['episode'])
        ep,nt,folder=native_game(j);game('只改该拍',folder,ep)
        if mode=='only':
            ep,_,folder=native_game(ss['omit']);game('完整候选只撤销该拍',folder,ep)
        out+=['','| 策略 | 拍 | 执行者位置 | 生命＋护盾 | 剩余冷却（循环） | 合法可攻 | 当拍指令 |','| --- | ---: | --- | ---: | ---: | --- | --- |']
        baseline=load(a['baseline'])
        for i in range(max(0,k-2),k+3):
            for tag,t in [('原',baseline),('单拍',nt)]:
                r=t[i];u=r['allies'].get(aid)
                if not u:continue
                legal='、'.join('e'+str(n-6) for n,x in enumerate(r['masks'][idx]) if n>=6 and x) or '无'
                out.append(f'| {tag} | {r["step"]} | ({u[1][0]:.2f}, {u[1][1]:.2f}) | {u[2]+u[3]:.1f} | {u[4]:.2f} | {legal} | {action(r["actions"][idx])} |')
        out+=['']
    (HERE/'逐拍对照窗口.md').write_text('\n'.join(out)+'\n')
if __name__=='__main__':run()
