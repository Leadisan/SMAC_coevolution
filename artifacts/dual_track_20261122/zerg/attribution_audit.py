"""Reconcile all four native policies on the same 300 game openings. Preserve the primary ledger."""
from collections import Counter,defaultdict
from itertools import combinations
from math import dist
import json
import sys
sys.dont_write_bytecode=True
from audit_dual import HERE,load,read,sha,save
from summarize_results import resample

ARMS=['forecast','refined','guardtree','refined_both']
NAMES=dict(zip(ARMS,['原部署','仅双人接敌','仅旧库决策树','组合']))
def changed(first,second):
    for x,y in zip(first,second):
        if x[:3]!=y[:3]:
            raise AssertionError('public states diverged before the first different action')
        if x[3]!=y[3]:
            return {'t':x[0], 'units':[k for k,(u,v) in enumerate(zip(x[3],y[3])) if u!=v],
                    'old_actions':x[3], 'new_actions':y[3]}
    assert len(first)==len(second),'different episode length without an observable action change'
    return None
def prefix_type(row):
    members=list(row[1].values())
    diameter=max(dist(x[1],y[1]) for x in members for y in members)
    return ('分散' if diameter>6 else '集中')+('有爆虫' if any(x[0]==9 for x in members) else '无爆虫')
def win(case,a):return int(case['outcomes'][a]=='win')
def pair_effect(cases,a,b):
    ds=[win(c,b)-win(c,a) for c in cases]
    key=a+'/'+b
    return {'n':len(ds),'gained':ds.count(1),'lost':ds.count(-1),'mean_pp':round(100*sum(ds)/len(ds),3),
            'ci95_pp':resample(ds),'changed_games':sum(c['first_changes'][key] is not None for c in cases)}
def interactions(cases):
    vals=[win(c,ARMS[3])-win(c,ARMS[1])-win(c,ARMS[2])+win(c,ARMS[0]) for c in cases]
    return {'mean_pp':round(100*sum(vals)/len(vals),3),'ci95_pp':resample(vals),'sum':sum(vals),
            'counts':dict(Counter(vals)),'nonzero_seeds':[c['seed'] for c,d in zip(cases,vals) if d]}
def run():
    primary=read(HERE/'confirmation_rows.json')
    assert sha(HERE/'confirmation_rows.json')==read(HERE/'attribution_protocol.json')['primary_rows']
    primary_by_key={(r['arm'],r['seed']):r for r in primary}
    manifest=read(HERE/'confirmation.json')['episodes']
    cases=[];rows=[]
    for i,ep in enumerate(manifest):
        results={a:load('confirmation',a,i) for a in ARMS}
        assert len({(r['seed'],r['initial'],r['scenario']) for r,t,p in results.values()})==1
        assert all(r['seed']==ep['sc2_seed'] and r['scenario']==ep['sha256'] for r,t,p in results.values())
        case={'seed':ep['sc2_seed'],'outcomes':{},'first_changes':{},'opening_type':prefix_type(results['forecast'][1][0]),'calls':{}}
        for arm,(r,trace,path) in results.items():
            row={k:r[k] for k in ('seed','arm','outcome','initial','scenario')}
            row['result_path']=str(path.relative_to(HERE))
            if arm in ('forecast','refined_both'):assert primary_by_key[arm,r['seed']]==row
            rows.append(row); case['outcomes'][arm]=r['outcome']
            counts=Counter()
            for value in trace:
                log=value[4]
                if isinstance(log,dict):
                    for label in ['entry','tree']:
                        if log.get(label):counts[label]+=1
            case['calls'][arm]=dict(counts)
        for a,b in combinations(ARMS,2):
            first=changed(results[a][1],results[b][1])
            if first is None:assert results[a][0]['outcome']==results[b][0]['outcome']
            case['first_changes'][a+'/'+b]=first
        cases.append(case)
    assert len(rows)==1200 and len({(r['seed'],r['arm']) for r in rows})==1200
    save(HERE/'attribution_rows.json',rows)
    summary={'cases':cases,'arms':{},'contrasts':{},'by_awakened':{},'by_opening':{}}
    for a in ARMS:
        summary['arms'][a]={'wins':sum(win(c,a) for c in cases),
            'wins_in_100':[sum(win(c,a) for c in cases[k:k+100]) for k in (0,100,200)],
            'outcomes':dict(Counter(c['outcomes'][a] for c in cases))}
    for a,b in combinations(ARMS,2): summary['contrasts'][a+'/'+b]=pair_effect(cases,a,b)
    summary['interaction']=interactions(cases)
    summary['by_win_pattern']=dict(Counter(''.join(str(win(c,a)) for a in ARMS) for c in cases))
    buckets=defaultdict(list)
    for c in cases:
        two=[c['first_changes']['forecast/'+a] is not None for a in ('refined','guardtree')]
        k={ (False,False):'两单臂均同轨',(True,False):'仅新技能单臂改令',(False,True):'仅旧库树单臂改令',(True,True):'两个单臂均改令'}[tuple(two)]
        buckets[k].append(c)
    for k,v in buckets.items():
        summary['by_awakened'][k]={'n':len(v),'wins':[sum(win(c,a) for c in v) for a in ARMS],
            'changed_combo':sum(c['first_changes']['forecast/refined_both'] is not None for c in v)}
    for k in sorted({c['opening_type'] for c in cases}):
        subset=[c for c in cases if c['opening_type']==k]
        summary['by_opening'][k]={'n':len(subset),'wins':[sum(win(c,a) for c in subset) for a in ARMS]}
    save(HERE/'attribution_audit.json',summary)
    report(summary)
def report(s):
    txt=['# 虫族 300 个相同开局的技能与决策树归因','',
        '在已完成原部署与组合的主比较后，补跑两条单独训练线各 300 场。四个版本和全部开局在首次测试前已经冻结。两条补充线与原结果逐局核对相同种子、阵容、初态及首次改令前的公开轨迹。','',
        '| 执行方案 | 胜局 | 三组各 100 局 | 相对原部署实际改令 | 挽回 / 丢胜 |','|---|---:|---|---:|---|']
    for a in ARMS:
        result=s['arms'][a];e=s['contrasts'].get('forecast/'+a)
        txt.append(f"| {NAMES[a]} | {result['wins']}/300 | {' / '.join(map(str,result['wins_in_100']))} | {e['changed_games'] if e else 0} | {e['gained'] if e else 0} / {e['lost'] if e else 0} |")
    txt+=['','## 固定另一条训练线时，变化了多少','',
        '| 同开局对照 | 净胜率差（百分点） | 配对重抽 95% 区间 | 胜局挽回 / 丢失 | 首次动作不同的开局 |','|---|---:|---|---:|---:|']
    for a,b in [('forecast','refined'),('guardtree','refined_both'),('forecast','guardtree'),('refined','refined_both')]:
        e=s['contrasts'][a+'/'+b]
        txt.append(f"| {NAMES[a]} → {NAMES[b]} | {e['mean_pp']:+.2f} | {e['ci95_pp']} | {e['gained']} / {e['lost']} | {e['changed_games']} |")
    intr=s['interaction']
    txt+=['',f"用组合胜局减两条单线胜局、再加回原部署胜局，交互为 {intr['sum']:+d} 局，折合 {intr['mean_pp']:+.2f} 个百分点，按相同开局重抽的 95% 区间为 {intr['ci95_pp']}。",'',
        '## 哪些开局发生行为分岔','',
        '| 在相同开局分别单独执行时 | 开局数 | 组合实际改令的开局 | 原部署 / 新技能 / 树 / 组合胜局 |','|---|---:|---:|---|']
    for k,row in s['by_awakened'].items():txt.append(f"| {k} | {row['n']} | {row['changed_combo']} | {' / '.join(map(str,row['wins']))} |")
    txt+=['','| 出生阵形与阵容 | 开局数 | 原部署 / 新技能 / 树 / 组合胜局 |','|---|---:|---|']
    for k,row in s['by_opening'].items():txt.append(f"| {k} | {row['n']} | {' / '.join(map(str,row['wins']))} |")
    txt+=['','动作分岔依实际下达的联合命令判断。整局交互同时包含早期移动改变后续机会的影响。以上分组用于回看组件作用，四组和三组开局上的比较均未用于修改冻结方案。']
    training=read(HERE/'training.json'); leave=read(HERE/'guard_tree.json')['leave_one_opening_out']
    txt+=['','## 开发训练的稳定性与运行核验','',
        '第一级树在 52 局训练开局中按整局四折留出，每折 13 个开局。下表逐个前缀评价选中的技能和时长，一局可能提供多个前缀。因此不能将表内前缀相加解释成独立完整对局的胜局数。','',
        '| 留出组 | 可比较前缀 | 建议启用 | 由未胜变胜 / 由胜变未胜 |','|---|---:|---:|---:|']
    for fold in training['group_holdouts']:
        flips=fold['flips'];txt.append(f"| {fold['fold']+1} | {fold['states']} | {fold['accepted']} | {flips.get('1',0)} / {flips.get('-1',0)} |")
    txt+=['',f"第二级许可树按 23 个不同开发开局各留出一次，{sum(v['accept'] for v in leave)} 个留出的首次机会获准启用，共净 {sum(v['delta'] for v in leave):+d} 胜。单个样本是否在训练集中会影响边界，仍需更多独立开发机会。"]
    cold=read(HERE/'cold_warm_validation.json')
    txt+=['', '另用单独冷启动的游戏进程复演两个开发开局，逐拍核对队伍可见位置、血量、冷却、全部五个动作与终局双方各单位血量。']
    txt.append('')
    for row in cold['cases']:
        txt.append(f"- 开局 {row['seed']}，共 {row['steps']} 拍，预热与冷启动的全部动作、公开状态及终局均一致。")
    (HERE/'虫族300局组件归因.md').write_text('\n'.join(txt)+'\n')
if __name__=='__main__':run()
