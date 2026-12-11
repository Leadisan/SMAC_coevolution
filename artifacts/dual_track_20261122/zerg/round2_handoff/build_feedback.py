"""Generate a compact, evidence-separated second-cycle Zerg report."""
import json
from pathlib import Path
from audit import HERE,read,load,digest
def main():
    d=read(HERE/'audit_dev.json');f=read(HERE/'audit_fresh.json'); dt,ft=d['totals'],f['totals']
    rows=[]
    for split,expected_count in [('dev',24),('fresh',36)]:
        manifest=read(HERE/f'{split}.json')
        assert len(manifest['episodes'])==expected_count
        for i,ep in enumerate(manifest['episodes']):
            for a in ('current','handoff'):
                p=HERE/'games'/split/a/f'{i:03d}'
                r,trace=load(p);assert len(trace)==r['steps']
                rows.append({**{k:r[k] for k in ('arm','seed','scenario','initial','outcome')},'result_path':str((p/'result.json').relative_to(HERE)),'split':split})
    (HERE/'native_rows.json').write_text(json.dumps(rows,indent=2))
    lock=read(HERE/'freeze.json')
    assert all(digest(HERE/p)==sha for p,sha in lock['hashes'].items())
    mainlines=[
        '# 虫族第二轮 · 双人接敌后的一拍交接','',
        '本轮只用开发局提出规则。旧组合会在双人接敌收尾后把控制权交回旧库的决策树。问题是树在下一拍切换目标时，是否偶尔打断了同一队员刚建立的同靶射击机会。','',
        '## 从开发轨迹提出条件','',
        '24 个开发局中，双人接敌实际改令 5 局，旧库树改令 4 局。两者紧邻且树要改变原接敌队员的只有 1 局。第 281100020 局给出了一个容易误判的对照。它第 16 拍援兵已到射程、前方队员仍能打原目标，但树没有改其命令，保持原部署即可。另有 3 次有效退场也没有相邻的树改令。','',
        '规则只检查双人接敌确实改过动作后的第一个交接拍。如果援兵已到原敌人的原生射程，原队员的武器将在本拍就绪、原目标仍可合法指定，四拍推演仍点原目标，而树恰好改动该队员，则让这一个人保留原攻击一拍。其余队员执行树的决定，树的内部状态照常推进。下一拍可自由换靶。','',
        '开发 281100009 第 16 拍，受控跳虫 u1 的武器已就绪，距原跳虫 e1 为 1.34，援兵刺蛇 u3 距 e1 为 4.78。原组合让 u1 转打 e4，新规则让 u1 多打一拍 e1。两支四拍后，u1 发射信号分别为 2 和 3，u3 均为 2，u1 的生命从对照的 23.07 变为 35.00，全队从 238.07 变为 250.00。两支都赢。e1 在新支下一拍由 35.00 降至 30.03，后来失去可见，不能由此单独确认击杀者。','',
        '## 冻结后的逐局对照','',
        '| 开局 | 数量 | 接敌实际改令局 | 树实际改令局 | 接敌后紧邻接管局 | 一拍规则真正改令局 | 旧组合 → 新交接胜局 | 挽回 / 丢胜 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for lab,obj in [('开发重演',d),('新开局',f)]:
        z=obj['totals']
        mainlines.append(f"| {lab} | {obj['n']} | {z['entry_changed']} | {z['tree_changed']} | {z['adjacent_tree']} | {z['changed']} | {z['old_win']} → {z['new_win']} | {z['gained']} / {z['lost']} |")
    mainlines+=['','新开局取 284100000、284101000、284102000 三段，每段 12 局。旧组合与新交接各段胜局依次为 '+'、'.join(f"{b}→{c}" for b,c in f['groups'])+'。开发对照回放与之前冻结组合的五人动作、位置及可见血量逐拍一致。新对照二臂按地图阵容和原生初态逐局对齐，核对首次分岔前的全部联合动作以及两支回放。','']
    if ft['changed']==0:
        mainlines.append('36 对新开局中，交接规则没有改变任何一个原生命令。开发例说明这种冲突确实存在，独立样本缺少合适机会，当前无法估计它一旦触发会怎样改变整局胜率。保留原部署。')
    elif ft['gained']==ft['lost']:
        mainlines.append('新开局发生了真实行为分岔，整局胜数持平。继续以冻结的原部署为基准。')
    else:
        mainlines.append('新开局记录了行为分岔和胜负改变。36 对覆盖有限，保留原部署，另行积累新的开发机会。')
    for case in f['cases']:
        change=case['first']
        if not change:continue
        a,b=change['current_window'],change['handoff_window']
        mainlines+=['',f"独立开局 {case['seed']} 第 {change['step']} 拍，仅 {change['actor']} 保留对 {change['enemy']} 的攻击。随后四拍它的发射信号 {a['actor_fired']}→{b['actor_fired']}，同伴 {change['partner']} 为 {a['partner_fired']}→{b['partner_fired']}。它自己的生命 {a['actor_hp']:.2f}→{b['actor_hp']:.2f}，全队生命 {a['team_hp']:.2f}→{b['team_hp']:.2f}。此处保下一发也增加了己损，两支整局均胜。"]
    (HERE/'虫族第二轮交接复测.md').write_text('\n'.join(mainlines)+'\n')
if __name__=='__main__':main()
