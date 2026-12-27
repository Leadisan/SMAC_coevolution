"""Post-registered description only, separate from every planner and runner."""
import json
from collections import Counter,defaultdict
import csv
from recheck import RUN,OUT,S,load,sha
def describe():
    verified=load(OUT/'rechecked.json')
    assert all(sha(RUN/k)==v for k,v in verified['hashes'].items())
    assert (RUN/'main.exit').read_text().strip()=='0'
    cases={c['case_id']:c for c in load(RUN/'panels/blind_600.json')['cases']}
    observations=defaultdict(dict)
    with (RUN/'paired.csv').open() as f:
        for x in csv.DictReader(f):
            if x['panel']=='blind_600':observations[x['seed'],x['case']][x['arm']]=x
    groups=defaultdict(Counter)
    for (s,key),v in observations.items():
        r=v['full']
        info=cases[key]
        t=info['reset_config']['team_gen']['ally_team']
        roster=''.join(str(t.count(u))+letter for u,letter in [('stalker','s'),('zealot','z'),('colossus','c')] if u in t)
        lay=info['geometry']
        ability=any(int(r[a]) for a in ('r1','r2','r3'))
        for cell in ('total',lay,roster+'_'+lay,roster,'wide' if int(r['wide']) else 'tight'):
            c=groups[cell]
            c.update(n=1,used=int(ability))
            for a in v:c[a]+=int(v[a]['won'])
            c['gain']+=int(r['won']>v['precommit']['won'])
            c['loss']+=int(r['won']<v['precommit']['won'])
    assert groups['total']['full']==2839 and groups['total']['precommit']==2830
    (OUT/'blind_breakdown.json').write_text(json.dumps(groups,indent=2,sort_keys=True))
    lines=['# V10 盲测结果复核','',
        '主实验共用 600 个开局，8 套独立训练结果逐局配对。105 项测试的 31,356 份实跑终局可追踪到 68,208 行逻辑对照。下表阵容与布局拆分用于解释，不作为额外显著性主张。','',
        '| 开局 | 记录数 | 初始库胜 | 预定胜 | 双向胜 | 相对预定救回 | 丢掉 | 调用新技能 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for cell in ['total','wide','tight','2s3z_reflect','2s3z_surrounded','3s2z_reflect','3s2z_surrounded']:
        values=groups[cell]
        lines.append('| '+cell+' | '+' | '.join(str(values[k]) for k in ['n','base','precommit','full','gain','loss','used'])+' |')
    lines+=['','## 净多 9 胜来自哪里','',
        '先在两边都关闭新增执行网络，保留各自分工和调用，双向组 2,807 胜，预定组 2,822 胜，前者少 15 胜。恢复各自新网络，双向组救回 63 局、丢掉 31 局，增加 32 胜。预定组救回 139 局、丢掉 131 局，增加 8 胜。两项相减，双向组因执行网络多得到 24 胜，抵消 15 胜差距后余 9 胜。该恒等式描述终版策略，不能分离训练轨迹之间的因果贡献。','',
        '八个训练种子中只有 s3300 和 s3400 在终版启用了新增执行网络，二者分别净增加 16 胜。其余六套改回父网络时动作和胜负均不变。与预定组比较，完整组胜率差为 +0.19 个百分点，交叉重采样 95% 区间为 −1.04 至 +1.48。','',
        '## 两项技能是否形成新配合','',
        '只有 s3300 的终版用了两项新增网络。关闭两项为 380 胜，只开第一项为 393 胜，只开第三项为 383 胜，同时开启为 396 胜。第三项的边际收益在两种条件下均为 3 胜。双差等于 0，开局重采样区间为 −1.67 至 +1.67 个百分点。有 4 局仅两项同时开启才赢，也有 2 局仅两项同时开启才输。该种子出现组合改变胜负的个案，总体互补收益缺少支持。','',
        '[主报告](../../runs/bicoskill_v10_1m_s3100/V10_REPORT.md) · [独立核验](rechecked.json) · [组合双差](interactions.json) · [逐分组结果](blind_breakdown.json)']
    (OUT/'BLIND.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':describe()
